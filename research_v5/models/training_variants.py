"""
Phase 3 - Section 7: Controlled Training Variants (T0-T6) & Crossed-Pair Matching Loss.

Prepared for future controlled execution ONLY (do NOT run full training in Phase 3).
Defines:
- CrossedPairMatchingLoss:
    D = Q11 + Q22 - Q12 - Q21
    L_match = ReLU(margin - D)   (and optional per-pair ReLU(margin/2 - (Q11-Q12)) + ReLU(margin/2 - (Q22-Q21)) control!)
- T0-T6 training variant specifications with identical seed, data budget, optimizer,
  LR, effective batch size, and checkpoint-selection criteria.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossedPairMatchingLoss(nn.Module):
    """
    2x2 Crossed-Pair Bilingual Matching Loss on [0, 1] normalized score space.
    Given pairs (S1, T1) and (S2, T2) (matched by length/LP/domain):
      D = Q11 + Q22 - Q12 - Q21
      L_match = ReLU(margin - D)

    Note on cancellation failure mode:
      If Q11 - Q12 = +0.50 and Q22 - Q21 = -0.35, then D = +0.15 >= margin
      even though the second pair failed! Therefore we also provide
      `per_pair_control=True` which enforces:
      0.5 * [ReLU(margin/2 - (Q11 - Q12)) + ReLU(margin/2 - (Q22 - Q21))]
      preventing one strong pair from masking failure on the other.
    """
    def __init__(self, margin: float = 0.10, per_pair_control: bool = False):
        super().__init__()
        self.margin = margin
        self.per_pair_control = per_pair_control

    def forward(self, q11: torch.Tensor, q22: torch.Tensor, q12: torch.Tensor, q21: torch.Tensor) -> torch.Tensor:
        if self.per_pair_control:
            half_m = 0.5 * self.margin
            l1 = F.relu(half_m - (q11 - q12))
            l2 = F.relu(half_m - (q22 - q21))
            l3 = F.relu(half_m - (q11 - q21))
            l4 = F.relu(half_m - (q22 - q12))
            return 0.25 * (l1 + l2 + l3 + l4).mean()
        d = q11 + q22 - q12 - q21
        return F.relu(self.margin - d).mean()


TRAINING_VARIANTS_T0_T6 = {
    "T0_orig_minilm_exp1": {
        "description": "Reproduced original MiniLM Exp1",
        "use_corrected_masking": False,
        "aux_objective": "none",
        "negative_sampling": "none",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 0.0,
    },
    "T1_corrected_multitask": {
        "description": "Corrected multitask implementation (verified masking + word-level metrics)",
        "use_corrected_masking": True,
        "aux_objective": "none",
        "negative_sampling": "none",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 0.0,
    },
    "T2_t1_random_pairwise_rank": {
        "description": "T1 + standard random-negative pairwise ranking loss",
        "use_corrected_masking": True,
        "aux_objective": "pairwise_ranking",
        "negative_sampling": "random_within_lp",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 2.0,
    },
    "T3_t1_len_matched_pairwise_rank": {
        "description": "T1 + length-matched pairwise ranking loss",
        "use_corrected_masking": True,
        "aux_objective": "pairwise_ranking",
        "negative_sampling": "length_matched_within_lp",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 2.0,
    },
    "T4_t1_random_crossed_match": {
        "description": "T1 + random-negative 2x2 crossed-pair matching loss",
        "use_corrected_masking": True,
        "aux_objective": "crossed_pair_match",
        "negative_sampling": "random_within_lp",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 2.0,
    },
    "T5_t1_len_matched_crossed_match": {
        "description": "T1 + length-matched 2x2 crossed-pair matching loss",
        "use_corrected_masking": True,
        "aux_objective": "crossed_pair_match",
        "negative_sampling": "length_matched_within_lp",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 2.0,
    },
    "T6_t1_len_domain_matched_crossed_match": {
        "description": "T1 + length & domain matched 2x2 crossed-pair matching loss",
        "use_corrected_masking": True,
        "aux_objective": "crossed_pair_match",
        "negative_sampling": "length_domain_matched_within_lp",
        "lambda_reg": 20.0, "lambda_tok": 2.0, "lambda_match": 2.0,
    },
}
