"""
Focal Loss Module for Token Error Detection (CSCA-QE v2.1).

Addresses severe class imbalance (OK >> BAD tokens) in machine translation error detection.
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.65, gamma: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha  # Weight for BAD class (class 1)
        self.gamma = gamma  # Focusing parameter
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits:  [B, L, 2] or [N, 2]
        targets: [B, L] or [N] with values in {0, 1} or ignore_index
        """
        logits_flat = logits.view(-1, 2)
        targets_flat = targets.view(-1)

        valid_mask = targets_flat != self.ignore_index
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        logits_valid = logits_flat[valid_mask]
        targets_valid = targets_flat[valid_mask]

        ce_loss = F.cross_entropy(logits_valid, targets_valid, reduction="none")
        probs = torch.softmax(logits_valid, dim=-1)
        p_t = probs.gather(1, targets_valid.unsqueeze(1)).squeeze(1)

        # Class weights: (1 - alpha) for OK (class 0), alpha for BAD (class 1)
        alpha_t = torch.where(targets_valid == 1, self.alpha, 1.0 - self.alpha)

        # Modulating factor
        focal_weight = alpha_t * torch.pow(1.0 - p_t, self.gamma)
        loss = focal_weight * ce_loss
        return loss.mean()
