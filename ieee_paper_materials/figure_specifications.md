# Figure Specifications — CSCA-QE IEEE Manuscript (Part 12)

Every figure depicts **only verified implemented components and measured outputs**.

1. **Fig. 1: Overall CSCA-QE Architecture**
   - *Purpose:* Show shared `MiniLM-L12` / `XLM-R-Base` encoder, pooling evolution (`[CLS]` v1 $\to$ Mean v2/v2.1 $\to$ `LightweightAttentionPooling` v2.2), `SentenceRegressionHead` ($\hat{\mu}, \log\sigma^2$), `TokenClassificationHead` ($L_{\text{tok}}$), and `RefinedAdaptiveConsistencyLoss` (with `stop_gradient` dashed arrow).
   - *Source:* `src/model.py`, `experiments/csca_qe_v22/src/model_v22.py`.
2. **Fig. 2: Sentence-Level and Token-Level Prediction Branches**
   - *Purpose:* Detail token masking (`target = -100` on source/special/pad tokens) vs valid MT tokens, and `[0,1]` normalized DA regression vs heteroscedastic NLL.
   - *Source:* `src/token_head.py`, `experiments/csca_qe_v21/src/focal_loss_v21.py`.
3. **Fig. 3: Cross-Signal Consistency Mechanism (v1 vs v2.1/v2.2)**
   - *Purpose:* Contrast v1 bidirectional gradients (collapsing `BAD-F1` to `0.0850`) against v2.1/v2.2 `bad_probs.detach()`, confidence weighting $2|p-0.5|$, $\sqrt{\bar{p}_w}$ severity curve, uncertainty attenuation, and sigmoid gate $\sigma(\theta_g)$.
   - *Source:* `src/consistency_loss.py`, `experiments/csca_qe_v21/src/adaptive_consistency_v21.py`.
4. **Fig. 4: Training Objective & Gradient Flow**
   - *Purpose:* Diagram $\mathcal{L}_{\text{reg}}, \mathcal{L}_{\text{tok}}, \mathcal{L}_{\text{cons}}, \mathcal{L}_{\text{rank}}$ and `WeightedRandomSampler` across 6 `en-X` LPs.
   - *Source:* `experiments/csca_qe_v22/src/train_v22.py`.
5. **Fig. 5: Experimental & Validation-Only Calibration Pipeline**
   - *Purpose:* Illustrate `train.parquet` (`2,400`) $\to$ `val.parquet` (`1,000` sample for early stopping, affine DA calibration, token temp $T$, threshold $\tau^*$) $\to$ matched `2,500`-UID (`2,443` valid) `challenge.parquet` evaluation.
   - *Source:* `experiments/csca_qe_v22/src/train_v22.py`, `evaluate_v22.py`.
6. **Fig. 6: Main Performance Comparison (`Pooled r` vs `Macro LP r`)**
   - *Axes:* X = Systems (`E1`, `E2`, `E5`, `E6`, `V21-A2`, `V21-D`, `v22_exp1 3-seed`, `v22_exp2`, `COMETKiwi` external); Y = Pearson $r$ (`0.0–0.7`).
   - *Source:* `experiments/csca_qe_v22/v22_comparison.csv`.
7. **Fig. 7: Ablation Comparison (Sentence $r$ vs Token AUROC & BAD-F1)**
   - *Axes:* Grouped bars for `V21-D`, `no_cons`, `no_rank`, `no_unc`, `v22_exp1`, `v22_exp2`.
   - *Source:* `experiments/csca_qe_v22/v22_ablation_comparison.csv`.
8. **Fig. 8: Language-Pair Performance (`en-X` Seen vs `X-en` Unseen)**
   - *Axes:* X = 9 LPs (`en-gu`, `en-hi`, `en-ml`, `en-mr`, `en-ta`, `en-te`, `et-en`, `ne-en`, `si-en`); Y = Pearson $r$ & Calibrated MAE.
   - *Source:* `experiments/csca_qe_v22/v22_language_analysis.csv`.
9. **Fig. 9: Uncertainty & Token Calibration Diagnostics**
   - *Purpose:* Plot `BAD-F1@0.50` vs `BAD-F1_Cal` against `Token_AUROC`, plus `Unc_Spearman` and `90%` interval coverage (`0.668` in `v22_exp2`).
   - *Source:* `experiments/csca_qe_v22/v22_token_analysis.csv`, `v22_uncertainty_analysis.csv`.
