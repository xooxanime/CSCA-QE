"""
CSCA-QE v2: Enhanced Cross-Signal Consistency-Aware Quality Estimation Model.

Integrates:
1. Stronger Pretrained Backbone (InfoXLM-large from COMETKiwi or XLM-RoBERTa-base)
2. Heteroscedastic Sentence Quality Head (normalized [0,1] training, raw-scale predictions)
3. Focal-Loss Token Error Head (Mitigating OK/BAD class imbalance)
4. Adaptive Cross-Signal Consistency (Severity-aware, confidence-weighted, stop-token-grad, gated)
5. Improved Language-Balanced Ranking (Within-language pairs + z-score standardization)
6. Uncertainty-Aware Cross-Task Fusion

CRITICAL FIX (v2.1): DA targets are normalized to [0,1] during loss computation.
Raw-scale predictions (0-100) are returned by multiplying by 100.0.
This prevents the heteroscedastic model from degenerate solutions where it
inflates log_var to zero out the squared-error term on the [0,100] scale.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from experiments.csca_qe_v2.src.adaptive_consistency import AdaptiveCrossSignalConsistencyLoss
from experiments.csca_qe_v2.src.improved_ranking import ImprovedLanguageBalancedRankingLoss
from experiments.csca_qe_v2.src.focal_loss import TokenFocalLoss

# DA score normalization constants (derived from full training set statistics)
DA_MIN = 0.0
DA_MAX = 100.0

def normalize_da(x: torch.Tensor) -> torch.Tensor:
    """Normalize raw DA scores (0-100) to [0,1]."""
    return x / DA_MAX

def denormalize_da(x: torch.Tensor) -> torch.Tensor:
    """Denormalize [0,1] predictions back to raw DA scale (0-100)."""
    return x * DA_MAX


class HeteroscedasticRegressionHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 2)  # [mean_normalized, log_variance]
        )

    def forward(self, pooled_features: torch.Tensor):
        out = self.ff(pooled_features)
        # mean is in [0,1] space (sigmoid to bound it)
        mean_norm = torch.sigmoid(out[:, 0])
        log_var = out[:, 1]
        return mean_norm, log_var


class TokenClassificationHeadV2(nn.Module):
    def __init__(self, hidden_dim: int, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_labels)
        )

    def forward(self, sequence_features: torch.Tensor):
        return self.classifier(sequence_features)


class CSCAQEV2Model(nn.Module):
    def __init__(
        self,
        backbone_name: str = "FacebookAI/xlm-roberta-base",
        cometkiwi_checkpoint: str = None,
        dropout: float = 0.1,
        # Objective toggles & weights
        use_adaptive_consistency: bool = True,
        use_improved_ranking: bool = True,
        use_token_focal_loss: bool = True,
        use_uncertainty: bool = True,
        stop_token_grad_in_consistency: bool = True,
        # Loss multipliers
        regression_weight: float = 1.0,
        token_weight: float = 5.0,
        consistency_weight: float = 0.2,
        ranking_weight: float = 0.2,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_adaptive_consistency = use_adaptive_consistency
        self.use_improved_ranking = use_improved_ranking
        self.use_token_focal_loss = use_token_focal_loss
        self.use_uncertainty = use_uncertainty

        self.regression_weight = regression_weight
        self.token_weight = token_weight
        self.consistency_weight = consistency_weight
        self.ranking_weight = ranking_weight

        # 1. Load backbone encoder
        try:
            self.encoder = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(backbone_name)

        # If COMETKiwi checkpoint path is provided, load compatible encoder weights
        if cometkiwi_checkpoint and os.path.exists(cometkiwi_checkpoint):
            print(f"Loading COMETKiwi pretrained encoder weights from {cometkiwi_checkpoint}...")
            ckpt = torch.load(cometkiwi_checkpoint, map_location="cpu")
            sd = ckpt["state_dict"]
            enc_sd = {k[len("encoder.model."):]: v for k, v in sd.items() if k.startswith("encoder.model.")}
            missing, unexpected = self.encoder.load_state_dict(enc_sd, strict=False)
            print(f"Loaded COMETKiwi encoder: {len(enc_sd)} keys (missing: {len(missing)}, unexpected: {len(unexpected)})")

        hidden_dim = self.encoder.config.hidden_size

        # 2. Heads
        self.regression_head = HeteroscedasticRegressionHead(hidden_dim, dropout=dropout)
        self.token_head = TokenClassificationHeadV2(hidden_dim, num_labels=2, dropout=dropout)

        # 3. Enhanced Losses
        self.focal_loss_fn = TokenFocalLoss(alpha=0.65, gamma=2.0)
        self.consistency_loss_fn = AdaptiveCrossSignalConsistencyLoss(
            stop_token_grad=stop_token_grad_in_consistency,
            use_severity_curve=True,
            use_confidence_weighting=True
        )
        self.ranking_loss_fn = ImprovedLanguageBalancedRankingLoss(base_margin=0.2, min_score_gap=0.25)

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

        # Average pooling over non-padding tokens (as in COMETKiwi)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        pooled = (seq_hidden * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)

        # Regression head: mean_norm in [0,1], log_var in normalized scale
        pred_mean_norm, pred_log_var = self.regression_head(pooled)

        # Return predictions in RAW (0-100) scale for evaluation/comparison
        pred_mean_raw = denormalize_da(pred_mean_norm)

        token_logits = self.token_head(seq_hidden)

        result = {
            "score": pred_mean_raw,          # RAW scale (0-100) for evaluation
            "score_norm": pred_mean_norm,     # [0,1] scale
            "log_var": pred_log_var if self.use_uncertainty else None,
            "token_logits": token_logits
        }

        if not return_loss or da_mean is None:
            return result

        # Compute individual task losses
        losses = {}

        # 1. Sentence Regression Loss (Heteroscedastic NLL in normalized [0,1] space)
        valid_da = ~torch.isnan(da_mean)
        if valid_da.sum() > 0:
            # CRITICAL FIX: Normalize targets to [0,1] for numerically stable heteroscedastic loss
            y_true_norm = normalize_da(da_mean[valid_da])
            y_pred_norm = pred_mean_norm[valid_da]

            if self.use_uncertainty:
                s = pred_log_var[valid_da].clamp(-5.0, 5.0)
                # Heteroscedastic NLL: 0.5 * exp(-s) * (y_norm - y_pred_norm)^2 + 0.5 * s
                # With normalized targets, squared error is bounded in [0,1], preventing
                # the degenerate solution where the model inflates s to minimize loss.
                reg_loss = 0.5 * torch.exp(-s) * torch.pow(y_true_norm - y_pred_norm, 2) + 0.5 * s
                losses["regression_loss"] = reg_loss.mean()
            else:
                losses["regression_loss"] = F.smooth_l1_loss(y_pred_norm, y_true_norm)
        else:
            losses["regression_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # 2. Token Error Detection Loss
        if token_labels is not None and (token_labels != -100).sum() > 0:
            if self.use_token_focal_loss:
                losses["token_loss"] = self.focal_loss_fn(token_logits, token_labels)
            else:
                weights = torch.tensor([1.0, 3.5], device=input_ids.device)
                losses["token_loss"] = F.cross_entropy(
                    token_logits.view(-1, 2),
                    token_labels.view(-1),
                    weight=weights,
                    ignore_index=-100
                )
        else:
            losses["token_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # 3. Adaptive Cross-Signal Consistency Loss
        # Pass NORMALIZED predictions so the consistency module works in a stable scale
        if self.use_adaptive_consistency and token_labels is not None:
            token_mask = (token_labels != -100) & (attention_mask.bool())
            losses["consistency_loss"] = self.consistency_loss_fn(
                token_logits=token_logits,
                token_mask=token_mask,
                da_pred=pred_mean_norm,          # [0,1] scale
                da_log_var=pred_log_var if self.use_uncertainty else None
            )
        else:
            losses["consistency_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # 4. Improved Language-Balanced Ranking Loss
        # Use NORMALIZED predictions for ranking so margins are scale-consistent
        if self.use_improved_ranking and language_pairs is not None and valid_da.sum() > 1:
            valid_indices = valid_da.nonzero(as_tuple=True)[0]
            losses["ranking_loss"] = self.ranking_loss_fn(
                pred_scores=pred_mean_norm[valid_indices],
                true_scores=normalize_da(da_mean[valid_indices]),
                language_pairs=[language_pairs[i] for i in valid_indices.tolist()]
            )
        else:
            losses["ranking_loss"] = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # Weighted total loss
        total_loss = (
            self.regression_weight * losses["regression_loss"] +
            self.token_weight * losses["token_loss"] +
            self.consistency_weight * losses["consistency_loss"] +
            self.ranking_weight * losses["ranking_loss"]
        )
        losses["total_loss"] = total_loss
        result["losses"] = losses
        return result
