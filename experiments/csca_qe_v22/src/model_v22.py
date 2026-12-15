"""
CSCA-QE v2.2 Model Architecture.

Preserves the MiniLM-L12 backbone (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
and core CSCA-QE multitask framework while introducing audit-driven improvements:
1. Lightweight Attention Pooling (vs. mean pooling) so sentence quality attends to error tokens.
2. Protected Token Error Detection (Focal Loss alpha=0.65, gamma=2.0) with validation temperature scaling.
3. Gradient-Isolated Adaptive Consistency (stop_token_grad=True) with severity sqrt curve.
4. Within-Language Balanced Ranking with z-score standardized targets.
5. Heteroscedastic Uncertainty Head (predicting normalized mean and log-variance).
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v21.src.focal_loss_v21 import TokenFocalLoss
from experiments.csca_qe_v21.src.adaptive_consistency_v21 import RefinedAdaptiveConsistencyLoss
from experiments.csca_qe_v21.src.language_ranking_v21 import ImprovedLanguageRankingLoss

DA_SCALE = 100.0

def normalize_da(x: torch.Tensor) -> torch.Tensor:
    return x / DA_SCALE

def denormalize_da(x: torch.Tensor) -> torch.Tensor:
    return x * DA_SCALE

class LightweightAttentionPooling(nn.Module):
    """Single-head additive attention pooling over valid attention-masked tokens."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn_proj = nn.Linear(hidden_dim, 1)

    def forward(self, seq_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn_proj(seq_hidden).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(~attention_mask.bool(), -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        return (seq_hidden * weights).sum(dim=1)  # [B, H]

class HeteroscedasticSentenceHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 2)  # [mean_norm_logit, log_var]
        )

    def forward(self, pooled_features: torch.Tensor):
        out = self.ff(pooled_features)
        mean_norm = torch.sigmoid(out[:, 0])
        log_var = out[:, 1]
        return mean_norm, log_var

class TokenErrorHead(nn.Module):
    def __init__(self, hidden_dim: int, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_labels)
        )

    def forward(self, seq_features: torch.Tensor):
        return self.classifier(seq_features)

class CSCAQEV22Model(nn.Module):
    def __init__(
        self,
        encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dropout: float = 0.1,
        use_attention_pooling: bool = True,
        token_loss_type: str = "focal",
        bad_token_weight: float = 3.5,
        use_adaptive_consistency: bool = False,
        use_improved_ranking: bool = False,
        use_uncertainty: bool = False,
        regression_weight: float = 20.0,
        token_weight: float = 2.0,
        consistency_weight: float = 0.15,
        ranking_weight: float = 0.20,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.use_attention_pooling = use_attention_pooling
        self.token_loss_type = token_loss_type
        self.bad_token_weight = bad_token_weight
        self.use_adaptive_consistency = use_adaptive_consistency
        self.use_improved_ranking = use_improved_ranking
        self.use_uncertainty = use_uncertainty

        self.regression_weight = regression_weight
        self.token_weight = token_weight
        self.consistency_weight = consistency_weight
        self.ranking_weight = ranking_weight

        try:
            self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_dim = self.encoder.config.hidden_size  # 384

        self.attn_pool = LightweightAttentionPooling(hidden_dim) if use_attention_pooling else None
        self.regression_head = HeteroscedasticSentenceHead(hidden_dim, dropout=dropout)
        self.token_head = TokenErrorHead(hidden_dim, num_labels=2, dropout=dropout)

        self.focal_loss_fn = TokenFocalLoss(alpha=0.65, gamma=2.0)
        self.consistency_loss_fn = RefinedAdaptiveConsistencyLoss(
            stop_token_grad=True,
            use_severity_curve=True,
            use_confidence_weighting=True
        )
        self.ranking_loss_fn = ImprovedLanguageRankingLoss(base_margin=0.15, min_score_gap=0.20)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_labels: torch.Tensor = None,
        da_mean: torch.Tensor = None,
        language_pairs: list = None,
        return_loss: bool = True
    ):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_hidden = outputs.last_hidden_state

        if self.attn_pool is not None:
            pooled = self.attn_pool(seq_hidden, attention_mask)
        else:
            mask_exp = attention_mask.unsqueeze(-1).float()
            pooled = (seq_hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)

        pred_mean_norm, pred_log_var = self.regression_head(pooled)
        pred_mean_raw = denormalize_da(pred_mean_norm)
        token_logits = self.token_head(seq_hidden)

        result = {
            "score": pred_mean_raw,
            "score_norm": pred_mean_norm,
            "log_var": pred_log_var if self.use_uncertainty else None,
            "token_logits": token_logits
        }

        if not return_loss or da_mean is None:
            return result

        losses = {}
        valid_da = ~torch.isnan(da_mean)
        if valid_da.sum() > 0:
            y_norm = normalize_da(da_mean[valid_da])
            p_norm = pred_mean_norm[valid_da]
            if self.use_uncertainty:
                s = pred_log_var[valid_da].clamp(-5.0, 5.0)
                reg_loss = 0.5 * torch.exp(-s) * torch.pow(y_norm - p_norm, 2) + 0.5 * s
                losses["regression_loss"] = reg_loss.mean()
            else:
                losses["regression_loss"] = F.smooth_l1_loss(p_norm, y_norm)
        else:
            losses["regression_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        if token_labels is not None and (token_labels != -100).sum() > 0:
            if self.token_loss_type == "focal":
                losses["token_loss"] = self.focal_loss_fn(token_logits, token_labels)
            else:
                weights = torch.tensor([1.0, self.bad_token_weight], device=input_ids.device)
                losses["token_loss"] = F.cross_entropy(
                    token_logits.view(-1, 2),
                    token_labels.view(-1),
                    weight=weights,
                    ignore_index=-100
                )
        else:
            losses["token_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        if self.use_adaptive_consistency and token_labels is not None:
            token_mask = (token_labels != -100) & (attention_mask.bool())
            losses["consistency_loss"] = self.consistency_loss_fn(
                token_logits=token_logits,
                token_mask=token_mask,
                da_pred_norm=pred_mean_norm,
                da_log_var=pred_log_var if self.use_uncertainty else None
            )
        else:
            losses["consistency_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        if self.use_improved_ranking and language_pairs is not None and valid_da.sum() > 1:
            valid_idx = valid_da.nonzero(as_tuple=True)[0]
            losses["ranking_loss"] = self.ranking_loss_fn(
                pred_scores_norm=pred_mean_norm[valid_idx],
                true_scores_norm=normalize_da(da_mean[valid_idx]),
                language_pairs=[language_pairs[i] for i in valid_idx.tolist()]
            )
        else:
            losses["ranking_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        total_loss = (
            self.regression_weight * losses["regression_loss"] +
            self.token_weight * losses["token_loss"] +
            self.consistency_weight * losses["consistency_loss"] +
            self.ranking_weight * losses["ranking_loss"]
        )
        losses["total_loss"] = total_loss
        result["losses"] = losses
        return result
