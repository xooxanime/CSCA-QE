"""Token-level error detection classification head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenClassificationHead(nn.Module):
    """
    Predicts word-level / token-level OK (0) or BAD (1) error labels.
    """
    def __init__(self, hidden_dim: int, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_labels = num_labels
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, sequence_hidden_states: torch.Tensor):
        """
        sequence_hidden_states: [batch_size, seq_len, hidden_dim]
        Returns:
            logits: [batch_size, seq_len, 2]
        """
        x = self.dropout(sequence_hidden_states)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

class TokenLoss(nn.Module):
    """
    Masked token-level cross-entropy loss with class-weighting and focal loss support.
    Ignores positions where target == -100 (padding, special tokens, source tokens).
    """
    def __init__(self, bad_weight: float = 3.5, use_focal: bool = False, gamma: float = 2.0):
        super().__init__()
        self.use_focal = use_focal
        self.gamma = gamma
        # OK weight = 1.0, BAD weight = bad_weight (to counteract ~80% OK vs 20% BAD imbalance)
        weights = torch.tensor([1.0, bad_weight], dtype=torch.float32)
        self.register_buffer("class_weights", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits: [batch_size, seq_len, 2]
        targets: [batch_size, seq_len] with values in {0, 1} or -100
        """
        # Flatten
        active_logits = logits.view(-1, 2)
        active_targets = targets.view(-1)

        # Mask -100
        active_mask = (active_targets >= 0)
        if active_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        valid_logits = active_logits[active_mask]
        valid_targets = active_targets[active_mask].long()

        if not self.use_focal:
            loss = F.cross_entropy(valid_logits, valid_targets, weight=self.class_weights.to(logits.device))
            return loss
        else:
            # Focal loss formulation: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
            ce_loss = F.cross_entropy(valid_logits, valid_targets, weight=self.class_weights.to(logits.device), reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
            return focal_loss.mean()

