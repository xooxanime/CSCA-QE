"""Sentence-level quality estimation regression head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SentenceRegressionHead(nn.Module):
    """
    Predicts sentence-level direct assessment quality score (0 to 100),
    and optionally predictive log-variance for heteroscedastic uncertainty.
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.1, predict_variance: bool = False):
        super().__init__()
        self.predict_variance = predict_variance
        
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        
        # Quality score output
        self.out_score = nn.Linear(hidden_dim, 1)
        
        # Optional log-variance head for heteroscedastic aleatoric uncertainty
        if self.predict_variance:
            self.out_log_var = nn.Linear(hidden_dim, 1)

    def forward(self, pooled_representation: torch.Tensor):
        """
        pooled_representation: [batch_size, hidden_dim]
        Returns:
            score: [batch_size] predicted quality score in range [0, 100]
            log_var: [batch_size] predicted log-variance (or None)
        """
        x = self.dropout(pooled_representation)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Score scaled to [0, 100] via sigmoid
        score_norm = torch.sigmoid(self.out_score(x)).squeeze(-1)
        score = score_norm * 100.0
        
        log_var = None
        if self.predict_variance:
            # Bound log-variance to prevent numerical instability: exp(s) in [0.01, 1000]
            log_var = torch.clamp(self.out_log_var(x).squeeze(-1), min=-4.6, max=6.9)
            
        return score, log_var

class RegressionLoss(nn.Module):
    """
    Modular regression loss supporting MSE, Smooth L1 (Huber),
    and Heteroscedastic Gaussian NLL loss.
    """
    def __init__(self, loss_type: str = "smooth_l1", beta: float = 2.0):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.beta = beta

    def forward(self, pred_score: torch.Tensor, target_score: torch.Tensor, pred_log_var: torch.Tensor = None):
        """
        pred_score: [batch_size]
        target_score: [batch_size]
        pred_log_var: [batch_size] or None
        """
        mask = ~torch.isnan(target_score)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred_score.device, requires_grad=True)

        p = pred_score[mask]
        t = target_score[mask]

        if pred_log_var is not None:
            # Heteroscedastic Gaussian Negative Log-Likelihood:
            # L = 0.5 * exp(-s) * (y - mu)^2 + 0.5 * s
            s = pred_log_var[mask]
            precision = torch.exp(-s)
            diff_sq = (p - t) ** 2
            loss = 0.5 * (precision * diff_sq + s)
            return loss.mean()

        if self.loss_type == "mse":
            return F.mse_loss(p, t)
        elif self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(p, t, beta=self.beta)
        elif self.loss_type == "l1":
            return F.l1_loss(p, t)
        else:
            raise ValueError(f"Unknown regression loss type: {self.loss_type}")

