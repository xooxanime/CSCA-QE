"""
Controlled Retraining Matrix (R1-R8) Specification (Section 6).

Prepared for future execution ONLY upon user approval (do NOT run expensive
full-backbone retraining in Phase 2). All variants share identical seeds {42,43,44},
data splits (data/processed/train.parquet, full val.parquet), optimizer (AdamW,
5e-5 encoder / 1.5e-4 heads), batch size 32, 2 epochs, LP-balanced sampling,
and full-val checkpoint selection.
"""

RETRAINING_MATRIX = {
    "R1_exp1_baseline": {
        "description": "Original MiniLM Exp1 (Attn Pool + Smooth L1 + Focal + Balanced)",
        "use_consistency": False,
        "mask_missing_annotations": True,
        "differentiable_concordance": False,
        "stop_token_grad": True,
        "gate_mode": "none",
        "token_loss_type": "focal",
        "consistency_weight": 0.0,
    },
    "R2_exp1_orig_consistency": {
        "description": "Exp1 + ORIGINAL unmasked consistency (direct baseline for R3/R4)",
        "use_consistency": True,
        "mask_missing_annotations": False,   # Buggy original behavior
        "differentiable_concordance": False, # Buggy boolean mask
        "stop_token_grad": True,
        "gate_mode": "learnable_unbounded",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R3_exp1_fixed_mask_only": {
        "description": "R2 + corrected missing-annotation masking ONLY (relative to R2)",
        "use_consistency": True,
        "mask_missing_annotations": True,
        "differentiable_concordance": False,
        "stop_token_grad": True,
        "gate_mode": "learnable_unbounded",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R4_exp1_fixed_grad_only": {
        "description": "R2 + corrected differentiable concordance gradient flow ONLY (relative to R2)",
        "use_consistency": True,
        "mask_missing_annotations": False,
        "differentiable_concordance": True,
        "stop_token_grad": True,
        "gate_mode": "learnable_unbounded",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R5_exp1_fixed_mask_and_grad": {
        "description": "Exp1 + corrected missing-label masking AND differentiable concordance",
        "use_consistency": True,
        "mask_missing_annotations": True,
        "differentiable_concordance": True,
        "stop_token_grad": True,
        "gate_mode": "learnable_unbounded",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R6_r5_fixed_gate": {
        "description": "R5 with fixed consistency weight (fixed_gate=1.0, lambda=0.15)",
        "use_consistency": True,
        "mask_missing_annotations": True,
        "differentiable_concordance": True,
        "stop_token_grad": True,
        "gate_mode": "fixed_1.0",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R7_r5_bounded_gate": {
        "description": "R5 with lower-bounded learnable gate (min_gate=0.10, prevents collapse to 0)",
        "use_consistency": True,
        "mask_missing_annotations": True,
        "differentiable_concordance": True,
        "stop_token_grad": True,
        "gate_mode": "bounded_0.10",
        "token_loss_type": "focal",
        "consistency_weight": 0.15,
    },
    "R8_exp1_weighted_ce": {
        "description": "Exp1 with class-weighted CE [1.0, 3.5] instead of Focal Loss",
        "use_consistency": False,
        "mask_missing_annotations": True,
        "differentiable_concordance": False,
        "stop_token_grad": True,
        "gate_mode": "none",
        "token_loss_type": "weighted_ce",
        "consistency_weight": 0.0,
    },
}
