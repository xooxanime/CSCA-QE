"""Language-balanced pairwise ranking objective (CSCA-QE Module E)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class LanguageBalancedRankingLoss(nn.Module):
    """
    Language-Balanced Pairwise Margin Ranking Loss.
    
    Constructs meaningful pairs where |y_i - y_j| > min_diff,
    stratifies pairs within language pairs to prevent high-resource pairs
    from dominating the gradient, and forces invariant relative ordering.
    """
    def __init__(self, margin: float = 2.0, min_score_diff: float = 5.0, enforce_within_language: bool = True):
        super().__init__()
        self.margin = margin
        self.min_score_diff = min_score_diff
        self.enforce_within_language = enforce_within_language

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor, lang_indices: torch.Tensor = None):
        """
        pred_scores: [batch_size] predicted continuous DA score
        target_scores: [batch_size] ground truth DA score
        lang_indices: [batch_size] integer language IDs (optional for within-language stratification)
        """
        device = pred_scores.device
        valid_mask = ~torch.isnan(target_scores)
        
        if valid_mask.sum() < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        p = pred_scores[valid_mask]
        t = target_scores[valid_mask]
        n = p.shape[0]

        # Pairwise differences
        diff_target = t.unsqueeze(1) - t.unsqueeze(0) # [n, n]
        diff_pred = p.unsqueeze(1) - p.unsqueeze(0)   # [n, n]

        # Pair condition: target difference must be statistically meaningful
        meaningful_diff = torch.abs(diff_target) >= self.min_score_diff

        # Upper triangular mask to avoid duplicate pairs and self-comparison
        triu_mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
        pair_mask = meaningful_diff & triu_mask

        # Language condition: prioritize pairs from the same language pair
        if self.enforce_within_language and lang_indices is not None:
            l = lang_indices[valid_mask]
            same_lang = (l.unsqueeze(1) == l.unsqueeze(0))
            # If same-language pairs exist, use only same-language pairs
            if (pair_mask & same_lang).sum() > 0:
                pair_mask = pair_mask & same_lang

        if pair_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        selected_diff_pred = diff_pred[pair_mask]
        selected_target_sign = torch.sign(diff_target[pair_mask])

        # Margin ranking loss: max(0, -sign(y_i - y_j) * (y_pred_i - y_pred_j) + margin)
        # Target: if y_i > y_j (sign=+1), we want y_pred_i > y_pred_j + margin
        ranking_loss = F.relu(-selected_target_sign * selected_diff_pred + self.margin).mean()

        return ranking_loss

