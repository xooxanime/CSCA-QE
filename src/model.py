"""CSCA-QE: Cross-Signal Consistency-Aware Quality Estimation Model."""
import os
import torch
import torch.nn as nn
from transformers import AutoModel

if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.regression_head import SentenceRegressionHead, RegressionLoss
from src.token_head import TokenClassificationHead, TokenLoss
from src.consistency_loss import CrossSignalConsistencyLoss
from src.ranking_loss import LanguageBalancedRankingLoss

class CSCAQEModel(nn.Module):
    """
    Cross-Signal Consistency-Aware Quality Estimation (CSCA-QE)
    
    A unified multilingual architecture featuring:
    1. Shared Multilingual Transformer Encoder (e.g. MiniLM or XLM-R)
    2. Sentence-level Quality Regression Head (with optional heteroscedastic uncertainty)
    3. Word-level OK/BAD Error Classification Head (with class weighting)
    4. Differentiable Cross-Signal Consistency Regularizer
    5. Language-Balanced Pairwise Ranking Objective
    """
    def __init__(
        self,
        encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dropout: float = 0.1,
        predict_variance: bool = False,
        use_focal_token_loss: bool = False,
        bad_token_weight: float = 3.5,
        regression_loss_type: str = "smooth_l1",
        consistency_weight: float = 0.1,
        ranking_weight: float = 0.1,
        token_weight: float = 1.0,
        regression_weight: float = 1.0,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        try:
            self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_dim = self.encoder.config.hidden_size

        self.regression_weight = regression_weight
        self.token_weight = token_weight
        self.consistency_weight = consistency_weight
        self.ranking_weight = ranking_weight

        # Task heads
        self.regression_head = SentenceRegressionHead(
            hidden_dim=hidden_dim,
            dropout=dropout,
            predict_variance=predict_variance
        )
        self.token_head = TokenClassificationHead(
            hidden_dim=hidden_dim,
            num_labels=2,
            dropout=dropout
        )

        # Loss modules
        self.regression_loss_fn = RegressionLoss(loss_type=regression_loss_type)
        self.token_loss_fn = TokenLoss(bad_weight=bad_token_weight, use_focal=use_focal_token_loss)
        self.consistency_loss_fn = CrossSignalConsistencyLoss()
        self.ranking_loss_fn = LanguageBalancedRankingLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_labels: torch.Tensor = None,
        da_mean: torch.Tensor = None,
        lang_id: torch.Tensor = None,
        token_type_ids: torch.Tensor = None,
        return_loss: bool = True
    ):
        # 1. Encode with shared multilingual transformer
        encoder_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)
        sequence_output = outputs.last_hidden_state # [batch_size, seq_len, hidden_dim]

        # Use CLS / BOS token representation for sentence pooling
        pooled_output = sequence_output[:, 0, :] # [batch_size, hidden_dim]

        # 2. Forward pass through task heads
        pred_score, pred_log_var = self.regression_head(pooled_output)
        token_logits = self.token_head(sequence_output)

        result = {
            "score": pred_score,
            "log_var": pred_log_var,
            "token_logits": token_logits
        }

        # 3. Compute loss terms if requested and targets provided
        if return_loss and (da_mean is not None or token_labels is not None):
            losses = {}
            total_loss = torch.tensor(0.0, device=input_ids.device)

            # Regression loss
            if da_mean is not None and self.regression_weight > 0:
                l_reg = self.regression_loss_fn(pred_score, da_mean, pred_log_var)
                losses["loss_regression"] = l_reg
                total_loss = total_loss + self.regression_weight * l_reg

            # Token-level classification loss
            if token_labels is not None and self.token_weight > 0:
                l_tok = self.token_loss_fn(token_logits, token_labels)
                losses["loss_token"] = l_tok
                total_loss = total_loss + self.token_weight * l_tok

            # Cross-signal consistency loss
            if self.consistency_weight > 0 and token_labels is not None:
                l_cons = self.consistency_loss_fn(pred_score, token_logits, token_labels)
                losses["loss_consistency"] = l_cons
                total_loss = total_loss + self.consistency_weight * l_cons

            # Language-balanced ranking loss
            if self.ranking_weight > 0 and da_mean is not None:
                l_rank = self.ranking_loss_fn(pred_score, da_mean, lang_id)
                losses["loss_ranking"] = l_rank
                total_loss = total_loss + self.ranking_weight * l_rank

            losses["loss_total"] = total_loss
            result["losses"] = losses

        return result
