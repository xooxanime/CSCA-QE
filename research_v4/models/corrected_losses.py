"""
Corrected Loss Modules for CSCA-QE (research_v4/models/corrected_losses.py).

Fixes all verified implementation bugs from Phase 1 & Phase 2 without touching
original repository files:
1. Proper missing-annotation masking (`valid_examples = token_mask.any(dim=1)`).
2. Safe denominator normalization (`denom.clamp(min=1e-6)` only on valid examples).
3. Differentiable pairwise concordance loss (ranking margin on `da_pred_norm` using
   valid-example detached `mapped_density` so gradients actually flow to `da_pred_norm`).
4. Optional fixed consistency weight OR bounded learnable gate (no collapse to 0).
5. Protected `stop_token_grad=True` option.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CorrectedAdaptiveConsistencyLoss(nn.Module):
    def __init__(
        self,
        stop_token_grad: bool = True,
        use_severity_curve: bool = True,
        use_confidence_weighting: bool = True,
        fixed_gate: float = None,
        initial_gate_logit: float = -1.5,
        min_gate: float = 0.05,
        margin: float = 0.05,
        concordance_weight: float = 0.5,
    ):
        super().__init__()
        self.stop_token_grad = stop_token_grad
        self.use_severity_curve = use_severity_curve
        self.use_confidence_weighting = use_confidence_weighting
        self.fixed_gate = fixed_gate
        self.min_gate = min_gate
        self.margin = margin
        self.concordance_weight = concordance_weight
        if fixed_gate is None:
            self.gate_param = nn.Parameter(torch.tensor(initial_gate_logit, dtype=torch.float32))
        else:
            self.register_parameter("gate_param", None)

    @property
    def gate(self) -> torch.Tensor:
        if self.fixed_gate is not None:
            return torch.tensor(self.fixed_gate)
        return self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(self.gate_param)

    def forward(
        self,
        token_logits: torch.Tensor,     # [B, L, 2]
        token_mask: torch.Tensor,       # [B, L] bool (valid target tokens with wtag != -100)
        da_pred_norm: torch.Tensor,     # [B] in [0, 1]
        da_log_var: torch.Tensor = None # [B] optional
    ) -> torch.Tensor:
        # 1. Explicit valid-example mask: exclude rows with NO token annotations!
        valid_examples = token_mask.any(dim=1)
        n_valid = int(valid_examples.sum().item())
        if n_valid == 0:
            return (da_pred_norm.sum() * 0.0) + (token_logits.sum() * 0.0)

        tok_logits_v = token_logits[valid_examples]
        tok_mask_v = token_mask[valid_examples]
        da_v = da_pred_norm[valid_examples]

        tok_probs = F.softmax(tok_logits_v, dim=-1)
        bad_probs = tok_probs[:, :, 1]
        bad_probs_eff = bad_probs.detach() if self.stop_token_grad else bad_probs

        if self.use_confidence_weighting:
            confidence = (bad_probs_eff - 0.5).abs() * 2.0
            weights = confidence * tok_mask_v.float()
            # Fallback to uniform mask if confidence is near 0 everywhere on a valid row
            row_w_sum = weights.sum(dim=1, keepdim=True)
            weights = torch.where(row_w_sum > 1e-6, weights, tok_mask_v.float())
        else:
            weights = tok_mask_v.float()

        denom = weights.sum(dim=1).clamp(min=1e-6)
        bad_density = (bad_probs_eff * weights).sum(dim=1) / denom

        mapped_density = torch.sqrt(bad_density.clamp(min=1e-6)) if self.use_severity_curve else bad_density
        degradation = 1.0 - da_v.clamp(0.0, 1.0)

        loss_pointwise = F.smooth_l1_loss(mapped_density, degradation, reduction="none")
        if da_log_var is not None:
            var = torch.exp(da_log_var[valid_examples].clamp(-5.0, 5.0)).squeeze(-1)
            unc_weight = torch.exp(-0.5 * var / (var.mean().detach() + 1e-6))
            loss_pointwise = loss_pointwise * unc_weight.detach()
        loss_agreement = loss_pointwise.mean()

        # 2. Differentiable concordance ranking on valid annotated examples ONLY:
        # Pair selection is conditioned on detached density gap > 0.05, and loss
        # penalizes (da_v[i] - da_v[j] + margin) when mapped_density[i] > mapped_density[j],
        # so gradients flow directly to da_pred_norm!
        loss_concordance = da_v.sum() * 0.0
        if n_valid > 1 and self.concordance_weight > 0:
            dens_diff = mapped_density.unsqueeze(1) - mapped_density.unsqueeze(0)  # [V, V]
            score_diff = da_v.unsqueeze(1) - da_v.unsqueeze(0)                    # [V, V]
            # Pairs where i clearly has MORE errors than j (dens_i > dens_j + 0.05)
            worse_i_mask = dens_diff.detach() > 0.05
            if worse_i_mask.any():
                # We want da_v[i] <= da_v[j] - margin  =>  da_v[i] - da_v[j] + margin <= 0
                violations = F.relu(score_diff[worse_i_mask] + self.margin)
                loss_concordance = violations.mean()

        gate_val = self.gate.to(token_logits.device)
        return gate_val * (loss_agreement + self.concordance_weight * loss_concordance)
