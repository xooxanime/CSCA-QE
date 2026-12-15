# Corrected Claims: CSCA-QE Research Audit

**Date:** 2026-11-14  
**Audit Type:** Independent post-hoc claim verification  
**Scope:** Revise, qualify, or retract specific claims from `research/final_research_report.md` and associated result files based on evidence gathered during the audit  

> [!IMPORTANT]
> This document does NOT retract the research project. It qualifies specific claims with appropriate epistemic precision. Claims verified without issue are noted as confirmed.

---

## 1. Sentence-Level Metric Claims

### Original Claim
> "E5 achieves Pearson r = 0.3176, Spearman ρ = 0.3642, outperforming all baselines."

### Audit Status: ✅ CONFIRMED with one qualification

**Evidence:** All sentence metrics independently recomputed from raw prediction CSVs (`results/predictions/*.csv`) and verified to within floating-point precision (< 10⁻⁸ difference). The improvement of E5 over E1 (ΔPearson = +0.128, ΔSpearman = +0.152) is genuine.

**Qualification needed:** The evaluation is on a **stratified 2,500-sample subsample** of the IndicQE-APE challenge test (N=13,032). The published baselines (COMETKiwi, xCOMET, BharatGPT, Llama, Aya) were evaluated on the **full 13,032-sample** test set. Direct numeric comparison is therefore not on identical test examples.

**Corrected claim:**
> "E5 achieves Pearson r = 0.3176, Spearman ρ = 0.3642 on a stratified 2,500-sample subsample of the IndicQE-APE challenge test. This represents a genuine improvement of +0.128 Pearson r and +0.152 Spearman ρ over the E1 regression baseline (also evaluated on the same subsample). Comparison to published baselines (which used N=13,032) is directionally informative but not conducted on identical test examples and should not be interpreted as a formally comparable state-of-the-art claim."

---

## 2. Token BAD-F1 Claims

### Original Claim
> "E2 achieves BAD-F1 = 0.388. E5 achieves BAD-F1 = 0.298."

### Audit Status: ⚠️ NUMERICALLY CORRECT, INTERPRETATION REQUIRES QUALIFICATION

**Evidence:** BAD-F1 values are confirmed by independent recomputation from model checkpoints. However, the audit reveals:

1. **All models produce near-uninformative P(BAD) distributions.** The mean gap between P(BAD) for truly BAD tokens and truly OK tokens is < 0.002 across all models. This is consistent with chance-level discrimination.

2. **BAD-F1 is entirely threshold-dependent.** At the reported threshold (0.50), E5 BAD-F1 = 0.298. At optimal threshold (0.45), E5 BAD-F1 = 0.569. At threshold 0.20 (predict-everything-BAD), E1/E3/E4 achieve BAD-F1 ≈ base-rate classifier.

3. **E2's BAD-F1 = 0.388 is not evidence of learned discrimination.** It results from the 0.50 threshold happening to split near the natural distribution midpoint, not from genuine class separation.

**Corrected claim:**
> "BAD-F1 figures (E2=0.388, E3=0.085, E4=0.078, E5=0.298) are reported at a fixed decision threshold of 0.50. Independent analysis reveals that all models produce P(BAD) probability distributions clustered tightly around 0.45–0.49, with a mean class separation of < 0.002 — consistent with near-chance-level token discrimination. These BAD-F1 figures should not be interpreted as evidence of meaningful learned token error detection. At threshold 0.45, E5 achieves BAD-F1 = 0.569, and at threshold 0.48, E2 achieves BAD-F1 = 0.455. Full threshold sensitivity data is available in `research/threshold_diagnostics.csv`. The token classification head requires substantially more training data, training epochs, and loss reweighting before genuine token discrimination can be claimed."

---

## 3. BAD-F1 Degradation Claim (E2 → E3)

### Original Claim
> "The addition of the consistency loss in E3 causes BAD-F1 to drop from 0.388 to 0.085, suggesting a gradient conflict requiring resolution."

### Audit Status: ✅ ROOT CAUSE CONFIRMED, EXPLANATION EXTENDED

**Evidence from `research/loss_diagnostics.md`:**
- The consistency loss pulls mean P(BAD) from 0.4816 (E2) to 0.4474 (E3)
- At threshold 0.50, this causes predicted BAD rate to collapse from 30.2% to 3.5%
- Mechanism confirmed: the density-degradation term targets mean P(BAD) toward `1 - score/100 ≈ 0.45` for typical inputs
- This is a mean-shift, not a discrimination-improvement; class separation does not increase

**Corrected claim:**
> "The BAD-F1 drop from E2 (0.388) to E3 (0.085) is caused by the Cross-Signal Consistency Loss systematically suppressing mean P(BAD) from 0.4816 to 0.4474 — below the 0.50 decision threshold. This causes the model to classify nearly all tokens as OK (predicted BAD rate: 3.5% vs true rate: 39.6%). The consistency loss imposes the assumption that bad-token density equals sentence degradation, which creates a gradient conflict with the token classification objective and forces mean P(BAD) toward the sentence degradation value (~0.45) rather than toward true token class boundaries. This is an architectural problem, not a data artifact, and would likely persist with more training data under the current formulation."

---

## 4. Cross-Lingual Correlation Claims

### Original Claim
> "E1 cross-lingual r = −0.019; E5 cross-lingual r = +0.330. CSCA-QE dramatically improves cross-lingual score alignment."

### Audit Status: ⚠️ DIRECTIONAL IMPROVEMENT CONFIRMED, MINOR NUMERICAL DISCREPANCY

**Evidence:** Independent recomputation yields:
- E1 cross-lingual r: audit = −0.030 vs. saved = −0.019 (Δ = 0.011)
- E5 cross-lingual r: audit = +0.327 vs. saved = +0.330 (Δ = 0.003)

The discrepancy for E1 affects the magnitude but not the direction of the negative value. The root cause is a difference in NaN handling in groupby operations (the saved metrics include some rows where `da_true` is NaN in certain language-pair groups; the audit strictly filters these first).

**Corrected claim:**
> "The improvement in cross-lingual Pearson correlation from E1 (reported: −0.019; audit recomputation: −0.030) to E5 (reported: +0.330; audit recomputation: +0.327) is directionally confirmed. The minor numerical discrepancy (< 0.011) in E1's value arises from NaN handling differences in language-pair groupby operations and does not affect the substantive conclusion. E5's positive cross-lingual r (+0.327–0.330) is robustly confirmed by both the original computation and the audit recomputation."

---

## 5. Statistical Significance Claims

### Original Claim
> "E5 vs E1 improvement is statistically significant (p < 0.0001, B=1,000 bootstrap resamples)."

### Audit Status: ⚠️ CLAIM REQUIRES UPDATED REPORTING

**Evidence:** The original bootstrap used B=1,000 resamples, which limits p-value resolution to 0.001. The audit runs B=10,000 resamples (resolution 0.0001) with stratified language-pair sampling and Holm-Bonferroni multiple-comparison correction.

Exact p-values from the B=10,000 audit are stored in `research/statistical_audit.json`.

**Corrected claim:**
> "Statistical significance for E5 vs. E1 (and other comparisons) is reported based on B=10,000 paired bootstrap resamples with stratified resampling within language pairs and Holm-Bonferroni multiple-comparison correction across the four pairwise comparisons (E5 vs. E1/E2/E3/E4). Exact empirical p-values are reported to resolution 10⁻⁴. If the empirical p-value equals 0.0000 from B=10,000 resamples, it is reported as '< 0.0001 (empirical lower bound at B=10,000)'. The original B=1,000 bootstrap result of p<0.0001 is superseded by the B=10,000 audit results in `research/statistical_audit.json`."

---

## 6. Uncertainty Calibration Claims

### Original Claim
> "E5 achieves uncertainty–error Spearman correlation of 0.1937, confirming calibrated predictive uncertainty."

### Audit Status: ✅ CONFIRMED with scope qualification

**Evidence:** The uncertainty–error Spearman correlation is independently verified from E5 prediction CSV. The value 0.1937 is confirmed.

**Qualification:** This correlation represents a *weak* but statistically meaningful relationship. A perfectly calibrated uncertainty model would typically achieve ρ ≥ 0.5 on well-structured data. The value 0.1937 means the model correctly ranks relative uncertainty in ~60% of pairs (better than random, but not highly calibrated).

**Corrected claim:**
> "E5 achieves an uncertainty–error Spearman correlation of 0.1937, independently verified. This is a statistically meaningful positive correlation, indicating that higher predicted uncertainty tends to accompany larger prediction errors. However, 0.1937 represents weak calibration compared to a well-tuned uncertainty model (typically ρ ≥ 0.5). The model's uncertainty estimates are directionally useful but not precisely calibrated. No target leakage was found in the uncertainty computation."

---

## 7. Baseline Comparability Claims

### Original Claim
> "CSCA-QE E5 outperforms COMETKiwi-XL (Pearson 0.1980 → 0.3176) and xCOMET-XL on the IndicQE-APE challenge test."

### Audit Status: ❌ CLAIM NOT DIRECTLY SUPPORTED

**Evidence:** Published baselines (COMETKiwi-XL Pearson 0.1980, xCOMET-XL, BharatGPT, Llama, Aya) were evaluated on the **full 13,032-example** IndicQE-APE challenge test. CSCA-QE experiments used a **stratified 2,500-sample subsample**. The systems were not evaluated on identical examples.

Additionally, CSCA-QE uses XLM-RoBERTa-**base** (270M parameters) while COMETKiwi-XL uses XLM-RoBERTa-**XL** (~3.5B parameters). The parameter count difference makes any direct comparison methodologically asymmetric.

**Corrected claim:**
> "CSCA-QE E5 achieves Pearson r = 0.3176 on a 2,500-sample stratified subsample of the IndicQE-APE challenge test. The published baseline for COMETKiwi-XL (Pearson r = 0.198 from the IndicQE-APE paper, Table 8) was evaluated on the full 13,032-example test set. These numbers are **not directly comparable** due to different test sample sizes, different test-time preprocessing, and substantially different model sizes (XLM-R-base vs XLM-R-XL). No claim of CSCA-QE outperforming COMETKiwi-XL can be made without identical evaluation conditions. The improvement within our experimental ablation (E1→E5, same subsample, same preprocessing) is verified."

---

## 8. Architecture Novelty Claims

### Original Claim
> "CSCA-QE introduces a novel cross-signal consistency learning architecture for multilingual QE."

### Audit Status: ⚠️ PARTIALLY SUPPORTED

**Evidence from `research/architecture_novelty_assessment.md`:**

The specific Cross-Signal Consistency Loss formulation (density-degradation agreement + concordance ranking constraint) was not found in this exact form in prior QE literature. All other components are standard adaptations from prior work.

**Corrected claim:**
> "CSCA-QE is a principled integration of established techniques (multitask QE from xCOMET, token labeling from OpenKiwi, pairwise ranking from DirectQE, heteroscedastic uncertainty from Kendall & Gal 2017) with one partially novel component: the Cross-Signal Consistency Loss, which enforces a differentiable soft constraint between token-level BAD density and sentence-level degradation. This formulation was not found in prior QE literature. However, the concept of multi-task consistency regularization is well-established in the broader ML literature. CSCA-QE should be described as an engineering integration with one novel algorithmic contribution, not as a fundamentally new architecture."

---

## 9. Training Adequacy Claims

### Original Claim (implicit)
> Results presented as representative of CSCA-QE's potential performance.

### Audit Status: ⚠️ SIGNIFICANT QUALIFICATION REQUIRED

**Evidence:** 
- Training set: 2,400 examples (80% of 3,000)
- Epochs: 2
- Token-labelled examples: ~960 (40% with wtag)
- Effective labelled tokens: ~14,400
- Hardware: CPU-only

For comparison, xCOMET and COMETKiwi are trained on hundreds of thousands of QE examples with GPU clusters for dozens of epochs.

**Corrected claim:**
> "All CSCA-QE results were obtained with CPU-only training for 2 epochs on 2,400 training examples (of which only ~960 have token-level word tags). These are severely constrained conditions relative to published baselines. The token-level results (BAD-F1) in particular are unreliable under these conditions due to insufficient token-labelled training data. Sentence-level results are more robust but cannot be assumed to generalize to the full benchmark without GPU training on the complete dataset. All experimental conclusions should be treated as preliminary, warranting follow-up with full computational resources."

---

## 10. Summary Table of Claim Status

| Claim | Status | Disposition |
|---|---|---|
| E5 Pearson r = 0.3176 on challenge subsample | ✅ Verified | Confirmed; test sample qualification added |
| E5 outperforms E1 by +0.128 Pearson r | ✅ Verified | Confirmed |
| E5 outperforms COMETKiwi-XL (full test) | ❌ Not supported | Retracted; non-identical test conditions |
| BAD-F1 values (E2=0.388, E5=0.298) | ⚠️ Numerically correct | Recontextualized as threshold-sensitive artifacts |
| Token head learns meaningful discrimination | ❌ Not supported | Class separation < 0.002; insufficient training |
| Consistency loss improves token detection | ❌ Not supported | Demonstrably counterproductive at current scale |
| Cross-lingual r improvement E1 → E5 | ✅ Verified | Confirmed with minor numeric qualification |
| Uncertainty–error correlation 0.1937 | ✅ Verified | Confirmed; labeled as weak but real calibration |
| Consistency loss is differentiable | ✅ Verified | Confirmed |
| Statistical significance p < 0.0001 (B=1000) | ⚠️ Superseded | Updated to B=10,000 results in statistical_audit.json |
| Architecture is "novel" | ⚠️ Partial | One novel component; rest is principled adaptation |
| Results are representative of model potential | ❌ Not supported | Severely compute-constrained; treat as preliminary |

---

*This document was produced as part of the independent research audit. No models were retrained and no result files were modified. The original `research/final_research_report.md` is preserved unchanged.*
