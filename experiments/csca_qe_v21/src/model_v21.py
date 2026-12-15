"""
CSCA-QE v2.1 Model Architecture for MiniLM-L12 Backbone.

Preserves the official MiniLM-L12 backbone (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
Integrates:
1. Multilingual MiniLM-L12 Shared Encoder (384 hidden dim, fast CPU inference)
2. Normalized Heteroscedastic Sentence Quality Head (Predicts [0,1] mean & log-variance)
3. Protected Token Classification Head (Weighted CE or Focal Loss with class weighting)
4. Refined Adaptive Cross-Signal Consistency (Stop-token-grad, severity-aware, gated)
5. Improved Language-Balanced Within-Language Ranking
6. Uncertainty-Aware Task Fusion
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from experiments.csca_qe_v21.src.focal_loss_v21 import TokenFocalLoss
from experiments.csca_qe_v21.src.adaptive_consistency_v21 import RefinedAdaptiveConsistencyLoss
from experiments.csca_qe_v21.src.language_ranking_v21 import ImprovedLanguageRankingLoss

# Score scaling constants
DA_SCALE = 100.0

def normalize_da(x: torch.Tensor) -> torch.Tensor:
    return x / DA_SCALE

def denormalize_da(x: torch.Tensor) -> torch.Tensor:
    return x * DA_SCALE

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
        mean_norm = torch.sigmoid(out[:, 0])  # Bounded in [0, 1]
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

class CSCAQEV21Model(nn.Module):
    def __init__(
        self,
        encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dropout: float = 0.1,
        # Component toggles
        token_loss_type: str = "weighted_ce",  # "weighted_ce" or "focal"
        bad_token_weight: float = 3.5,
        use_adaptive_consistency: bool = True,
        stop_token_grad_in_consistency: bool = True,
        use_improved_ranking: bool = True,
        use_uncertainty: bool = True,
        # Loss multipliers
        regression_weight: float = 30.0,
        token_weight: float = 1.5,
        consistency_weight: float = 0.20,
        ranking_weight: float = 0.20,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.token_loss_type = token_loss_type
        self.bad_token_weight = bad_token_weight
        self.use_adaptive_consistency = use_adaptive_consistency
        self.stop_token_grad_in_consistency = stop_token_grad_in_consistency
        self.use_improved_ranking = use_improved_ranking
        self.use_uncertainty = use_uncertainty

        self.regression_weight = regression_weight
        self.token_weight = token_weight
        self.consistency_weight = consistency_weight
        self.ranking_weight = ranking_weight

        # 1. Load MiniLM-L12 Backbone
        try:
            self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_dim = self.encoder.config.hidden_size  # 384 for MiniLM-L12

        # 2. Task Heads
        self.regression_head = HeteroscedasticSentenceHead(hidden_dim, dropout=dropout)
        self.token_head = TokenErrorHead(hidden_dim, num_labels=2, dropout=dropout)

        # 3. Loss Functions
        self.focal_loss_fn = TokenFocalLoss(alpha=0.65, gamma=2.0)
        self.consistency_loss_fn = RefinedAdaptiveConsistencyLoss(
            stop_token_grad=stop_token_grad_in_consistency,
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
        seq_hidden = outputs.last_hidden_state  # [B, L, H]

        # Mean pooling over valid attention tokens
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

        # 1. Sentence Regression Loss (Normalized Heteroscedastic NLL)
        valid_da = ~torch.isnan(da_mean)
        if valid_da.sum() > 0:
            y_norm = normalize_da(da_mean[valid_da])
            p_norm = pred_mean_norm[valid_da]

            if self.use_uncertainty:
                s = pred_log_var[valid_da].clamp(-5.0, 5.0)
                # Bounded Heteroscedastic NLL on [0, 1] target space
                reg_loss = 0.5 * torch.exp(-s) * torch.pow(y_norm - p_norm, 2) + 0.5 * s
                losses["regression_loss"] = reg_loss.mean()
            else:
                losses["regression_loss"] = F.smooth_l1_loss(p_norm, y_norm)
        else:
            losses["regression_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # 2. Token Error Detection Loss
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

        # 3. Adaptive Cross-Signal Consistency Loss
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

        # 4. Improved Language-Balanced Ranking Loss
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
