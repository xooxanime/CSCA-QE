"""
Improved Language-Balanced Ranking Module for CSCA-QE v2.

Key Enhancements over v1:
1. Strict Within-Language Pairing: Pairs are constructed solely between examples of the same language pair.
2. Language-Conditioned Score Normalization: z-score standardization within each language group
   so margin thresholds have uniform statistical meaning across language pairs.
3. Adaptive Margin: Margin scaled by the empirical z-score distance.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedLanguageBalancedRankingLoss(nn.Module):
    def __init__(self, base_margin: float = 0.2, min_score_gap: float = 0.25):
        super().__init__()
        self.base_margin = base_margin
        self.min_score_gap = min_score_gap # in z-score units

    def forward(
        self,
        pred_scores: torch.Tensor,       # [B] in original scale [0, 100]
        true_scores: torch.Tensor,       # [B] in original scale [0, 100]
        language_pairs: list             # list of length B, e.g. ['en-hi', 'en-ta', ...]
    ) -> torch.Tensor:
        """
        Computes pairwise margin ranking loss strictly within each language pair.
        """
        B = pred_scores.size(0)
        if B < 2:
            return torch.tensor(0.0, device=pred_scores.device, requires_grad=True)

        device = pred_scores.device
        loss_list = []

        # Group indices by language pair
        lp_to_indices = {}
        for idx, lp in enumerate(language_pairs):
            lp_to_indices.setdefault(lp, []).append(idx)

        for lp, indices in lp_to_indices.items():
            if len(indices) < 2:
                continue

            idx_tensor = torch.tensor(indices, device=device)
            group_true = true_scores[idx_tensor]
            group_pred = pred_scores[idx_tensor]

            # Language-conditioned z-score standardization
            mu = group_true.mean()
            std = group_true.std().clamp(min=1e-5)
            z_true = (group_true - mu) / std

            # Pairwise comparisons within this language pair
            # [N, N]
            diff_z = z_true.unsqueeze(1) - z_true.unsqueeze(0)
            diff_pred = group_pred.unsqueeze(1) - group_pred.unsqueeze(0)

            # Mask where item i is meaningfully better than item j
            valid_pairs = diff_z > self.min_score_gap
            if valid_pairs.sum() == 0:
                continue

            # Scale margin by the true score difference: larger gap -> larger margin requirement
            # Normalized margin: base_margin * diff_z (or fixed base_margin)
            target_margin = self.base_margin * diff_z[valid_pairs].clamp(max=2.0)
            pred_gap = diff_pred[valid_pairs]

            # We want pred_gap > target_margin (i.e. pred_i - pred_j >= target_margin)
            violations = F.relu(target_margin - pred_gap)
            loss_list.append(violations.mean())

        if not loss_list:
            return torch.tensor(0.0, device=device, requires_grad=True)

        return torch.stack(loss_list).mean()
