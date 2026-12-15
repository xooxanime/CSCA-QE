"""Cross-Signal Consistency Module connecting sentence-level DA and token-level error density."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossSignalConsistencyLoss(nn.Module):
    """
    Differentiable Cross-Signal Consistency Loss (CSCA-QE Module D).
    
    Enforces mathematical coherence between:
    1. Sentence-level predicted quality score q_hat in [0, 1]
    2. Expected token error density p_bar_BAD in [0, 1]
    
    Mitigates the 'axis_a4' signal conflict identified in the benchmark
    where high-quality holistic scores contradict dense token errors.
    """
    def __init__(self, beta: float = 0.1, concordance_weight: float = 0.5, slack: float = 0.05):
        super().__init__()
        self.beta = beta
        self.concordance_weight = concordance_weight
        self.slack = slack

    def forward(self, pred_scores: torch.Tensor, token_logits: torch.Tensor, token_targets: torch.Tensor):
        """
        pred_scores: [batch_size] continuous predicted score in [0, 100]
        token_logits: [batch_size, seq_len, 2]
        token_targets: [batch_size, seq_len] with MT tokens >= 0, special/padding = -100
        """
        batch_size, seq_len, _ = token_logits.shape
        device = pred_scores.device

        # 1. Compute token-level BAD probabilities
        token_probs = F.softmax(token_logits, dim=-1)
        bad_probs = token_probs[:, :, 1] # [batch_size, seq_len]

        # 2. Mask to only valid MT tokens
        mt_mask = (token_targets >= 0).float() # [batch_size, seq_len]
        mt_lengths = mt_mask.sum(dim=-1).clamp(min=1.0) # [batch_size]

        # Expected error density per segment
        expected_bad_density = (bad_probs * mt_mask).sum(dim=-1) / mt_lengths # [batch_size]

        # 3. Normalized sentence quality degradation: e_hat = 1.0 - (score / 100.0)
        norm_quality = (pred_scores / 100.0).clamp(min=0.0, max=1.0)
        predicted_sentence_degradation = 1.0 - norm_quality

        # Only compute on examples that actually carry token supervision
        valid_examples = (token_targets >= 0).any(dim=-1)
        if valid_examples.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        e_hat = predicted_sentence_degradation[valid_examples]
        p_bar = expected_bad_density[valid_examples]

        # A. Density-Degradation Smooth L1 Agreement with slack
        diff = torch.abs(e_hat - p_bar)
        excess_diff = F.relu(diff - self.slack)
        density_loss = F.smooth_l1_loss(excess_diff, torch.zeros_like(excess_diff), beta=self.beta)

        # B. Concordance Ranking Constraint across batch pairs:
        # If sentence i has higher token error rate than sentence k (p_bar[i] > p_bar[k]),
        # then sentence i must receive lower quality score than sentence k (score[i] < score[k])
        concordance_loss = torch.tensor(0.0, device=device)
        n_valid = valid_examples.sum().item()
        if n_valid > 1 and self.concordance_weight > 0:
            p_bar_diff = p_bar.unsqueeze(1) - p_bar.unsqueeze(0) # [N, N]
            score_diff = pred_scores[valid_examples].unsqueeze(1) - pred_scores[valid_examples].unsqueeze(0) # [N, N]
            
            # Target ordering: sign of error density difference
            # If p_bar[i] > p_bar[k], target sign is -1 (score[i] < score[k])
            pair_mask = torch.abs(p_bar_diff) > 0.1 # Significant difference
            if pair_mask.sum() > 0:
                target_sign = -torch.sign(p_bar_diff[pair_mask])
                # Margin ranking loss: max(0, -target_sign * score_diff + margin)
                concordance_loss = F.relu(-target_sign * score_diff[pair_mask] / 100.0 + 0.05).mean()

        total_consistency = density_loss + self.concordance_weight * concordance_loss
        return total_consistency

