"""
Token Focal Loss and Error Detection Protection Module for CSCA-QE v2.

Addresses token OK/BAD class imbalance and hard negative mining.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenFocalLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.65,      # Weight for class 1 (BAD)
        gamma: float = 2.0,       # Focusing parameter for hard examples
        ignore_index: int = -100
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, L, 2]
        targets: [B, L]
        """
        valid_mask = targets != self.ignore_index
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        flat_logits = logits[valid_mask]   # [N, 2]
        flat_targets = targets[valid_mask] # [N]

        # Log probabilities
        log_probs = F.log_softmax(flat_logits, dim=-1)
        probs = torch.exp(log_probs)

        # Gather target prob
        target_log_probs = log_probs.gather(dim=-1, index=flat_targets.unsqueeze(1)).squeeze(1) # [N]
        target_probs = probs.gather(dim=-1, index=flat_targets.unsqueeze(1)).squeeze(1)         # [N]

        # Focal weighting: (1 - p_t)^gamma
        focal_weight = torch.pow(1.0 - target_probs, self.gamma)

        # Class weighting alpha
        alpha_weights = torch.where(
            flat_targets == 1,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1.0 - self.alpha, device=logits.device)
        )

        loss = -alpha_weights * focal_weight * target_log_probs
        return loss.mean()
