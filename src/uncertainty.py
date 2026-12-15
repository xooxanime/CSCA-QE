"""Uncertainty estimation methods: Monte Carlo Dropout and Heteroscedastic Aleatoric modeling."""
import torch
import torch.nn as nn
import numpy as np

class MCDropoutPredictor:
    """
    Monte Carlo Dropout for epistemic uncertainty estimation.
    Enables dropout at inference time and conducts K stochastic forward passes.
    """
    def __init__(self, model: nn.Module, num_samples: int = 10):
        self.model = model
        self.num_samples = num_samples

    def enable_dropout(self):
        """Enable dropout layers while keeping batchnorm/layernorm in eval mode."""
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def predict(self, batch: dict):
        """
        Runs K stochastic passes.
        Returns:
            mean_score: [batch_size]
            std_score: [batch_size] (epistemic uncertainty)
        """
        self.model.eval()
        self.enable_dropout()
        
        preds = []
        for _ in range(self.num_samples):
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids")
            )
            score = outputs["score"].cpu().numpy()
            preds.append(score)

        self.model.eval()
        preds = np.array(preds) # [num_samples, batch_size]
        mean_score = np.mean(preds, axis=0)
        std_score = np.std(preds, axis=0)

        return mean_score, std_score

class HeteroscedasticPredictor:
    """
    Heteroscedastic aleatoric uncertainty predictor.
    Extracts sigma = sqrt(exp(log_var)) directly from the regression head.
    """
    @staticmethod
    def extract_uncertainty(log_var: torch.Tensor):
        """
        log_var: [batch_size] predicted log-variance
        Returns:
            std: [batch_size] predictive standard deviation
        """
        if log_var is None:
            return None
        var = torch.exp(log_var)
        std = torch.sqrt(var)
        return std.detach().cpu().numpy()

