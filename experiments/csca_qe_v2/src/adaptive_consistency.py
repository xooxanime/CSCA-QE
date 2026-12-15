"""
Adaptive Cross-Signal Consistency Module for CSCA-QE v2.

Key Enhancements over v1:
1. Severity-Aware Consistency: Non-linear mapping reflecting that even a single
   critical error drops sentence quality severely (asymmetric Huber/margin).
2. Confidence-Weighted Consistency: Token contributions weighted by certainty |p - 0.5| * 2.
3. Stop-Gradient Option for Token Head: Prevents regression interference from crushing token logits.
4. Uncertainty-Modulated Consistency: Attenuates consistency loss when predictive variance is high.
5. Learnable Consistency Gate: Dynamically balances consistency pressure during training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveCrossSignalConsistencyLoss(nn.Module):
    def __init__(
        self,
        stop_token_grad: bool = True,
        use_severity_curve: bool = True,
        use_confidence_weighting: bool = True,
        initial_gate_logit: float = -2.0, # sigmoid(-2.0) ~ 0.12
        margin: float = 0.05
    ):
        super().__init__()
        self.stop_token_grad = stop_token_grad
        self.use_severity_curve = use_severity_curve
        self.use_confidence_weighting = use_confidence_weighting
        self.margin = margin
        
        # Learnable gating parameter (trained via gradient descent)
        self.gate_param = nn.Parameter(torch.tensor(initial_gate_logit, dtype=torch.float32))

    @property
    def gate(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_param)

    def forward(
        self,
        token_logits: torch.Tensor,       # [B, L, 2]
        token_mask: torch.Tensor,         # [B, L] bool
        da_pred: torch.Tensor,            # [B] in [0, 1] normalized scale
        da_log_var: torch.Tensor = None   # [B] optional log variance
    ) -> torch.Tensor:
        """
        Computes the adaptive consistency loss.
        IMPORTANT: da_pred must be in NORMALIZED [0,1] scale (not raw 0-100).
        This matches how model_v2.py calls this module since v2.1.
        """
        B = token_logits.size(0)
        if B == 0 or token_mask.sum() == 0:
            return torch.tensor(0.0, device=token_logits.device, requires_grad=True)

        # 1. Compute token probabilities
        tok_probs = F.softmax(token_logits, dim=-1)  # [B, L, 2]
        bad_probs = tok_probs[:, :, 1]               # [B, L]

        # Crucial protection: stop gradients into token head if enabled
        if self.stop_token_grad:
            bad_probs_for_cons = bad_probs.detach()
        else:
            bad_probs_for_cons = bad_probs

        # 2. Confidence weighting: tokens with high certainty |p - 0.5| have higher weight
        if self.use_confidence_weighting:
            confidence = (bad_probs_for_cons - 0.5).abs() * 2.0  # [0, 1]
            effective_weights = confidence * token_mask.float()
        else:
            effective_weights = token_mask.float()

        # Compute weighted bad token density per sentence
        denom = effective_weights.sum(dim=1).clamp(min=1e-6)
        bad_density = (bad_probs_for_cons * effective_weights).sum(dim=1) / denom  # [B], in [0, 1]

        # 3. Sentence degradation target in [0, 1]
        # da_pred is already in [0,1] (normalized), so degradation = 1 - quality
        degradation = (1.0 - da_pred.clamp(0.0, 1.0))  # [B]

        # 4. Severity-Aware non-linear mapping:
        # A single critical error causes severe degradation; sqrt or sub-linear mapping models this
        if self.use_severity_curve:
            # sqrt mapping reflects that small BAD density causes disproportionately high degradation
            mapped_density = torch.sqrt(bad_density.clamp(min=1e-6))
        else:
            mapped_density = bad_density

        # Smooth L1 penalty between mapped bad density and sentence degradation
        loss_pointwise = F.smooth_l1_loss(mapped_density, degradation, reduction="none")

        # 5. Attenuate by predictive uncertainty if available: exp(-sigma^2)
        if da_log_var is not None:
            var = torch.exp(da_log_var.clamp(-5.0, 5.0)).squeeze(-1)
            unc_weight = torch.exp(-0.5 * var / (var.mean().detach() + 1e-6))
            loss_pointwise = loss_pointwise * unc_weight.detach()

        loss_agreement = loss_pointwise.mean()

        # 6. Concordance ranking consistency constraint between sentence pairs
        loss_concordance = torch.tensor(0.0, device=token_logits.device)
        if B > 1:
            # For pairs where da_pred[i] > da_pred[j] (i is higher quality)
            score_diff = da_pred.unsqueeze(1) - da_pred.unsqueeze(0)      # [B, B]
            density_diff = mapped_density.unsqueeze(1) - mapped_density.unsqueeze(0) # [B, B]

            # High quality should correspond to low bad density:
            # If da_pred[i] > da_pred[j], expect mapped_density[i] < mapped_density[j]
            # Penalty if mapped_density[i] - mapped_density[j] > -margin
            pair_mask = score_diff > 0.05  # noticeable score gap (0.05 in [0,1] = 5 points in [0,100])
            if pair_mask.sum() > 0:
                violations = F.relu(density_diff + self.margin) # should be negative
                loss_concordance = violations[pair_mask].mean()

        total_loss = self.gate * (loss_agreement + 0.5 * loss_concordance)
        return total_loss
