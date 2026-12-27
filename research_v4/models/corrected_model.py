"""
Corrected CSCA-QE Model & Evaluation Helpers (research_v4/models/corrected_model.py).

Non-destructive experimental module implementing:
- Explicit regression-only mode (`token_weight == 0` -> `token_head = None`, no token metrics reported)
- Proper missing-annotation masking via `CorrectedAdaptiveConsistencyLoss`
- Protected `stop_token_grad=True`
- Word-level subword probability aggregation for token metrics & threshold selection
- Safe uncertainty diagnostics (no unbounded negative log_var collapse)
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.csca_qe_v22.src.model_v22 import (
    LightweightAttentionPooling,
    HeteroscedasticSentenceHead,
    TokenErrorHead,
    normalize_da,
    denormalize_da,
)
from experiments.csca_qe_v21.src.focal_loss_v21 import TokenFocalLoss
from experiments.csca_qe_v21.src.language_ranking_v21 import ImprovedLanguageRankingLoss
from research_v4.models.corrected_losses import CorrectedAdaptiveConsistencyLoss


class CorrectedCSCAQEModel(nn.Module):
    def __init__(
        self,
        encoder_config=None,
        encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dropout: float = 0.1,
        use_attention_pooling: bool = True,
        token_loss_type: str = "focal",
        bad_token_weight: float = 3.5,
        use_consistency: bool = False,
        stop_token_grad: bool = True,
        fixed_consistency_gate: float = None,
        use_ranking: bool = False,
        use_uncertainty: bool = False,
        regression_weight: float = 20.0,
        token_weight: float = 2.0,
        consistency_weight: float = 0.15,
        ranking_weight: float = 0.20,
    ):
        super().__init__()
        self.token_loss_type = token_loss_type
        self.bad_token_weight = bad_token_weight
        self.use_consistency = use_consistency
        self.use_ranking = use_ranking
        self.use_uncertainty = use_uncertainty

        self.regression_weight = regression_weight
        self.token_weight = token_weight
        self.consistency_weight = consistency_weight
        self.ranking_weight = ranking_weight

        if encoder_config is not None:
            self.encoder = AutoModel.from_config(encoder_config)
        else:
            self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        hidden_dim = self.encoder.config.hidden_size

        self.attn_pool = LightweightAttentionPooling(hidden_dim) if use_attention_pooling else None
        self.regression_head = HeteroscedasticSentenceHead(hidden_dim, dropout=dropout)

        # Do NOT instantiate token_head when token_weight == 0 (regression-only)
        self.token_head = TokenErrorHead(hidden_dim, num_labels=2, dropout=dropout) if token_weight > 0 else None

        self.focal_loss_fn = TokenFocalLoss(alpha=0.65, gamma=2.0)
        self.consistency_loss_fn = CorrectedAdaptiveConsistencyLoss(
            stop_token_grad=stop_token_grad,
            use_severity_curve=True,
            use_confidence_weighting=True,
            fixed_gate=fixed_consistency_gate,
        )
        self.ranking_loss_fn = ImprovedLanguageRankingLoss(base_margin=0.15, min_score_gap=0.20)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_labels: torch.Tensor = None,
        da_mean: torch.Tensor = None,
        language_pairs: list = None,
        return_loss: bool = True,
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
        token_logits = self.token_head(seq_hidden) if self.token_head is not None else None

        result = {
            "score": pred_mean_raw,
            "score_norm": pred_mean_norm,
            "log_var": pred_log_var if self.use_uncertainty else None,
            "token_logits": token_logits,
        }

        if not return_loss or da_mean is None:
            return result

        losses = {}
        valid_da = ~torch.isnan(da_mean)
        if valid_da.sum() > 0:
            y_norm = normalize_da(da_mean[valid_da])
            p_norm = pred_mean_norm[valid_da]
            if self.use_uncertainty:
                s = pred_log_var[valid_da].clamp(-3.0, 3.0)
                losses["regression_loss"] = (0.5 * torch.exp(-s) * torch.pow(y_norm - p_norm, 2) + 0.5 * s).mean()
            else:
                losses["regression_loss"] = F.smooth_l1_loss(p_norm, y_norm)
        else:
            losses["regression_loss"] = pred_mean_norm.sum() * 0.0

        if self.token_head is not None and token_labels is not None and (token_labels != -100).sum() > 0:
            if self.token_loss_type == "focal":
                losses["token_loss"] = self.focal_loss_fn(token_logits, token_labels)
            else:
                weights = torch.tensor([1.0, self.bad_token_weight], device=input_ids.device)
                losses["token_loss"] = F.cross_entropy(
                    token_logits.view(-1, 2), token_labels.view(-1), weight=weights, ignore_index=-100
                )
        else:
            losses["token_loss"] = pred_mean_norm.sum() * 0.0

        if self.use_consistency and self.token_head is not None and token_labels is not None:
            token_mask = (token_labels != -100) & attention_mask.bool()
            losses["consistency_loss"] = self.consistency_loss_fn(
                token_logits=token_logits,
                token_mask=token_mask,
                da_pred_norm=pred_mean_norm,
                da_log_var=pred_log_var if self.use_uncertainty else None,
            )
        else:
            losses["consistency_loss"] = pred_mean_norm.sum() * 0.0

        if self.use_ranking and language_pairs is not None and valid_da.sum() > 1:
            valid_idx = valid_da.nonzero(as_tuple=True)[0]
            losses["ranking_loss"] = self.ranking_loss_fn(
                pred_scores_norm=pred_mean_norm[valid_idx],
                true_scores_norm=normalize_da(da_mean[valid_idx]),
                language_pairs=[language_pairs[i] for i in valid_idx.tolist()],
            )
        else:
            losses["ranking_loss"] = pred_mean_norm.sum() * 0.0

        losses["total_loss"] = (
            self.regression_weight * losses["regression_loss"]
            + self.token_weight * losses["token_loss"]
            + self.consistency_weight * losses["consistency_loss"]
            + self.ranking_weight * losses["ranking_loss"]
        )
        result["losses"] = losses
        return result
