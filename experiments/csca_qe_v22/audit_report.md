# CSCA-QE v2.2 Phase 1: Automated Research Audit Report

## 1. Executive Summary of Audit Findings

Before training any CSCA-QE v2.2 models, we audited all existing datasets (`train.parquet`, `val.parquet`, `challenge.parquet`), preprocessing/alignment (`src/tokenizer.py`, `src/dataset.py`), evaluation code (`experiments/csca_qe_v21/src/evaluate_v21.py`), and matched 2,500-example test predictions across **E5 (v1)**, **E6 (v2)**, **COMETKiwi**, **V21-A1**, **V21-A2**, and **V21-D**.

Four critical findings explain all observed performance gaps:

1. **Distribution Shift & Missing Reverse Directions (`X-en`)**:
   - `train.parquet` (2,400 rows; 233 missing `da_mean`) and `val.parquet` (3,081 rows; 31 missing `da_mean`) contain **only** 6 `en-X` pairs (`en-gu`, `en-hi`, `en-ml`, `en-mr`, `en-ta`, `en-te`) with mean DA = **76.09** (train) and **71.10** (val).
   - The matched challenge test slice (2,500 rows; 2,443 valid DA) includes **3 unseen reverse-direction OOD pairs**: `et-en` (mean DA = **54.13**), `ne-en` (mean DA = **36.40**), and `si-en` (mean DA = **51.08**).
   - Because v2.1 models predict high scores (`76.6–84.8`) on `ne-en` and `si-en`, **cross-lingual Pearson drops to `-0.2112` (`V21-D`) and `-0.0836` (`V21-A2`)**, dragging down **pooled Pearson $r$** (`0.1804`–`0.2426`) even when **within-language Macro-$r$** is `0.3031`–`0.3122`.

2. **Why E5 and E6 Have Higher Pooled Pearson ($0.3176$ and $0.3370$)**:
   - **E5 (v1)** exhibits tighter prediction spread (`yp_std = 5.07`) and slightly lower predictions on `ne-en` (`77.94`) than `en-ta` (`80.52`), yielding `cross_lingual_r = 0.3268`.
   - **E6 (v2)** uses **XLM-R-Base (278M)**, achieving stronger within-language Macro-$r$ (`0.3789`) and positive `cross_lingual_r` (`0.1755`).
   - **COMETKiwi (560M InfoXLM-Large)** achieves `cross_lingual_r = 0.9128` (`ne-en` mean = `0.4751` vs. `en-ta` `0.5940`), yielding pooled $r = 0.6698$.

3. **Telugu (`en-te`) & Reverse-Direction Performance**:
   - `en-te` performs near zero across **every** model, including `E5` ($r=0.0391$), `E6` ($r=0.0403$), `V21-A2` ($r=0.0085$), `V21-D` ($r=0.0599$), and **even COMETKiwi ($r=0.1666$)**. This indicates intrinsic label noise / low signal-to-noise in the `en-te` challenge annotations rather than a v2.1-specific bug.
   - `ne-en` and `si-en` actually achieve reasonable *within-language* ranking in `V21-D` (`r = 0.2299` and `r = 0.3150`), proving the problem is **uncalibrated score offset** (`MAE = 45.96` and `34.44`), not total representation failure.

4. **Token BAD-F1 Threshold Artifact vs. True Discrimination (AUROC/AUPRC)**:
   - `V21-D` achieved `BAD-F1 = 0.5674` at `th = 0.20`, **but its Token AUROC is `0.4752`** (below random `0.50`!). At `th = 0.20` (the lower bound of the grid), nearly all tokens are predicted `BAD`, inflating F1 via ~100% recall against a ~40% BAD base rate.
   - By contrast, **`V21-A1` (`AUROC = 0.5987`, `AUPRC = 0.4814`)** and **`V21-A2` (`AUROC = 0.5815`, `AUPRC = 0.4635`)** have genuine token discrimination. Adding `regression_weight = 30.0` + heteroscedastic NLL + consistency/ranking in `V21-D` degraded token AUROC from `0.5987` to `0.4752`.
   - **Focal Loss threshold sensitivity**: Focal Loss ($\alpha=0.65, \gamma=2.0$) compresses probabilities below `0.50`, causing default `0.50` F1 to drop (`0.1762`) despite strong AUROC (`0.5815`).

5. **Uncertainty-Error Spearman Near Zero (`0.0177` in `V21-D`)**:
   - `V21-D` predicted uncertainty has `mean = 0.1145, std = 0.0342` (not collapsed to a constant, but narrow). However, on unseen `ne-en`/`si-en` where `|err| = 34–46`, the model is **overconfident** (low predicted variance), destroying global rank correlation between uncertainty and `|err|`.
   - Meanwhile, `E5_v1` achieved `uncertainty_corr = 0.1937` and `E6_v2` achieved `0.1789`.

6. **Data & Evaluation Pipeline Integrity Check**:
   - `src/tokenizer.py` correctly aligns word-level `OK/BAD` tags to MT subwords, masks source/special tokens with `-100`, and truncates proportionally at `max_length=128`.
   - `evaluate_v21.py` evaluates on the exact matched 2,500 UIDs (`2,443` non-NaN DA) and selects `optimal_threshold` strictly on `val.parquet`.

---

## 2. Targeted Design Decisions for CSCA-QE v2.2 (Max 2 New Experiments, Max 2 Epochs)

Based strictly on this audit, we select **two focused, high-leverage architectural experiments** (preserving `paraphrase-multilingual-MiniLM-L12-v2` and max 2 epochs):

1. **`v22_exp1_attn_pool_focal` (Lightweight Attention Pooling + Focal Loss + Gradient-Isolated Consistency + Language-Balanced Batch Sampling, NO Heteroscedastic NLL)**:
   - *Targets*: Sentence-level generalization & Token AUROC preservation.
   - *Changes*:
     - Replace mean pooling with **lightweight attention pooling** over valid tokens so the sentence head attends to error-bearing tokens rather than averaging over all tokens.
     - Use **Smooth L1** ($\lambda_{\text{reg}} = 20.0$) instead of Heteroscedastic NLL (which degraded token AUROC in `V21-D`), paired with **Focal Loss** ($\alpha=0.65, \gamma=2.0$, $\lambda_{\text{tok}}=2.0$) + **Temperature Scaling** on validation for calibrated token probabilities.
     - Use **Language-Pair-Balanced Batch Sampling** (`WeightedRandomSampler` / balanced batching) so `en-gu`, `en-hi`, `en-ml`, `en-mr`, `en-ta`, `en-te` are equally represented and intra-language ranking has dense pairs.

2. **`v22_exp2_full_calibrated` (Attention Pooling + Protected Weighted-CE/Focal + Adaptive Consistency + Within-LP Ranking + Post-hoc Validation Affine Calibration + Refined Uncertainty)**:
   - *Targets*: Full CSCA-QE v2.2 unified architecture testing whether **Attention Pooling + Balanced Sampling + Validation-Derived Affine Calibration** improves both pooled & macro correlation while maintaining Token AUROC > 0.58 and informative uncertainty.
