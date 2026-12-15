"""
Language Generalization & Balanced Ranking Module for CSCA-QE v2.1.

Core Innovations:
1. Strict Within-Language Pairing:
   Prevents cross-lingual scale divergence from corrupting ranking gradients.
2. Language-Conditioned Z-Score Standardization:
   z = (y - mean_LP) / std_LP, making margins scale-invariant across language pairs.
3. Adaptive Score-Gap Margins:
   Margin scales smoothly with the true statistical gap between pairs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedLanguageRankingLoss(nn.Module):
    def __init__(self, base_margin: float = 0.15, min_score_gap: float = 0.20):
        super().__init__()
        self.base_margin = base_margin
        self.min_score_gap = min_score_gap  # in z-score units

    def forward(
        self,
        pred_scores_norm: torch.Tensor,   # [B] in [0, 1]
        true_scores_norm: torch.Tensor,   # [B] in [0, 1]
        language_pairs: list             # list of length B, e.g. ['en-hi', 'en-mr', ...]
    ) -> torch.Tensor:
        B = pred_scores_norm.size(0)
        if B < 2:
            return torch.tensor(0.0, device=pred_scores_norm.device, requires_grad=True)

        device = pred_scores_norm.device
        loss_list = []

        lp_to_indices = {}
        for idx, lp in enumerate(language_pairs):
            lp_to_indices.setdefault(lp, []).append(idx)

        for lp, indices in lp_to_indices.items():
            if len(indices) < 2:
                continue

            idx_tensor = torch.tensor(indices, device=device)
            group_true = true_scores_norm[idx_tensor]
            group_pred = pred_scores_norm[idx_tensor]

            # Within-language z-score standardization
            mu = group_true.mean()
            std = group_true.std().clamp(min=1e-5)
            z_true = (group_true - mu) / std

            diff_z = z_true.unsqueeze(1) - z_true.unsqueeze(0)        # [N, N]
            diff_pred = group_pred.unsqueeze(1) - group_pred.unsqueeze(0)  # [N, N]

            valid_pairs = diff_z > self.min_score_gap
            if valid_pairs.sum() == 0:
                continue

            target_margin = self.base_margin * diff_z[valid_pairs].clamp(max=2.0)
            pred_gap = diff_pred[valid_pairs]

            # Violations: we want pred_gap >= target_margin
            violations = F.relu(target_margin - pred_gap)
            loss_list.append(violations.mean())

        if not loss_list:
            return torch.tensor(0.0, device=device, requires_grad=True)

        return torch.stack(loss_list).mean()
