"""
Refined Adaptive Cross-Signal Consistency Module for CSCA-QE v2.1.

Core Innovations:
1. Strict Stop-Gradient on Token Logits:
   Prevents high-quality sentence dominance (mean DA=76) from pulling BAD error probabilities to 0.
2. Severity-Aware Mapping:
   sqrt(p_BAD) non-linear curve reflecting that even sparse BAD tokens cause severe human quality drop.
3. Confidence Weighting:
   Weights token error density by decision certainty |p - 0.5| * 2.0.
4. Uncertainty Attenuation:
   Attenuates consistency penalty when predictive variance s is high.
5. Learnable Gating:
   Smooth sigmoid gate parameterized by a learnable scalar.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class RefinedAdaptiveConsistencyLoss(nn.Module):
    def __init__(
        self,
        stop_token_grad: bool = True,
        use_severity_curve: bool = True,
        use_confidence_weighting: bool = True,
        initial_gate_logit: float = -1.5,
        margin: float = 0.05
    ):
        super().__init__()
        self.stop_token_grad = stop_token_grad
        self.use_severity_curve = use_severity_curve
        self.use_confidence_weighting = use_confidence_weighting
        self.margin = margin
        self.gate_param = nn.Parameter(torch.tensor(initial_gate_logit, dtype=torch.float32))

    @property
    def gate(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_param)

    def forward(
        self,
        token_logits: torch.Tensor,       # [B, L, 2]
        token_mask: torch.Tensor,         # [B, L] bool
        da_pred_norm: torch.Tensor,       # [B] in [0, 1] normalized scale
        da_log_var: torch.Tensor = None   # [B] optional log variance
    ) -> torch.Tensor:
        B = token_logits.size(0)
        if B == 0 or token_mask.sum() == 0:
            return torch.tensor(0.0, device=token_logits.device, requires_grad=True)

        tok_probs = F.softmax(token_logits, dim=-1)
        bad_probs = tok_probs[:, :, 1]  # [B, L]

        # Critical protection: stop gradients into token head so regression does not suppress BAD recall
        if self.stop_token_grad:
            bad_probs_eff = bad_probs.detach()
        else:
            bad_probs_eff = bad_probs

        if self.use_confidence_weighting:
            confidence = (bad_probs_eff - 0.5).abs() * 2.0  # [0, 1]
            effective_weights = confidence * token_mask.float()
        else:
            effective_weights = token_mask.float()

        denom = effective_weights.sum(dim=1).clamp(min=1e-6)
        bad_density = (bad_probs_eff * effective_weights).sum(dim=1) / denom  # [B] in [0, 1]

        # Sentence degradation in [0, 1]
        degradation = (1.0 - da_pred_norm.clamp(0.0, 1.0))

        if self.use_severity_curve:
            mapped_density = torch.sqrt(bad_density.clamp(min=1e-6))
        else:
            mapped_density = bad_density

        loss_pointwise = F.smooth_l1_loss(mapped_density, degradation, reduction="none")

        # Uncertainty attenuation: if predictive variance is high, attenuate consistency penalty
        if da_log_var is not None:
            var = torch.exp(da_log_var.clamp(-5.0, 5.0)).squeeze(-1)
            unc_weight = torch.exp(-0.5 * var / (var.mean().detach() + 1e-6))
            loss_pointwise = loss_pointwise * unc_weight.detach()

        loss_agreement = loss_pointwise.mean()

        # Concordance ranking: sentences with higher quality should have lower error density
        loss_concordance = torch.tensor(0.0, device=token_logits.device)
        if B > 1:
            score_diff = da_pred_norm.unsqueeze(1) - da_pred_norm.unsqueeze(0)  # [B, B]
            density_diff = mapped_density.unsqueeze(1) - mapped_density.unsqueeze(0)  # [B, B]

            pair_mask = score_diff > 0.05  # Noticeable score gap (0.05 in [0,1] = 5 DA points)
            if pair_mask.sum() > 0:
                violations = F.relu(density_diff + self.margin)
                loss_concordance = violations[pair_mask].mean()

        total_loss = self.gate * (loss_agreement + 0.5 * loss_concordance)
        return total_loss
