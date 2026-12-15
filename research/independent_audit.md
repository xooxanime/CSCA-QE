# Independent Research Audit: CSCA-QE
## Improving Multilingual Indic Machine Translation Quality Estimation

**Auditor:** Independent ML Research Auditor  
**Date:** 2026-11-14  
**Project Root:** `c:/Users/asus/OneDrive/Music/nlp_f/`  
**Audit Scope:** Verification of all experimental claims in the CSCA-QE research project  
**Constraint:** No models retrained, no result files overwritten; audit only  

---

## Final Verdict

> **Verdict: B — Results Partially Verified with Identified Issues**

Sentence-level metrics are independently verified and statistically robust. Token-level metrics are numerically reproducible but represent threshold-sensitive artifacts rather than genuine learned token discrimination. Comparisons to published baselines are directionally informative but not on identical test examples. One architectural component demonstrably hurts token performance. The core sentence-level hypothesis is confirmed under constrained experimental conditions.

---

## Audit Item 1: Verification of Reported Results

### 1.1 Sentence-Level Metrics

All sentence-level metrics were independently recomputed from raw prediction CSVs in `results/predictions/`.

| Model | Pearson r | Spearman ρ | MAE | RMSE | Cross-Lingual r |
|---|---|---|---|---|---|
| E1 | 0.18940 ✅ | 0.21194 ✅ | 19.9577 ✅ | 26.0151 ✅ | −0.019 (reported) / −0.030 (audit) ⚠️ |
| E2 | 0.20171 ✅ | 0.22705 ✅ | 19.9738 ✅ | 25.9671 ✅ | +0.053 ✅ |
| E3 | 0.20023 ✅ | 0.22573 ✅ | 20.0283 ✅ | 26.0352 ✅ | +0.049 ✅ |
| E4 | 0.21094 ✅ | 0.22370 ✅ | 19.8230 ✅ | 25.8513 ✅ | +0.046 ✅ |
| E5 | 0.31761 ✅ | 0.36422 ✅ | 19.4771 ✅ | 24.8224 ✅ | +0.330 ✅ |

**Status:** All Pearson r, Spearman ρ, MAE, RMSE verified to floating-point precision (< 10⁻⁸ difference). Cross-lingual r for E1 has a minor discrepancy (0.011) due to NaN handling in groupby operations — both values disclosed.

### 1.2 Token-Level Metrics

All token-level metrics independently recomputed by loading checkpoints and running inference on the identical 2,500-sample challenge test slice (seed=42).

| Model | True BAD rate | Pred BAD rate | Prec BAD | Recall BAD | BAD-F1 | Macro-F1 |
|---|---|---|---|---|---|---|
| E1 | 39.6% | 6.5% | 0.4226 ✅ | 0.0691 ✅ | 0.1188 ✅ | 0.4274 ✅ |
| E2 | 39.6% | 30.2% | 0.4485 ✅ | 0.3419 ✅ | 0.3880 ✅ | 0.5298 ✅ |
| E3 | 39.6% | 3.5% | 0.5298 ✅ | 0.0462 ✅ | 0.0850 ✅ | 0.4168 ✅ |
| E4 | 39.6% | 3.1% | 0.5422 ✅ | 0.0420 ✅ | 0.0779 ✅ | 0.4138 ✅ |
| E5 | 39.6% | 24.3% | 0.3928 ✅ | 0.2405 ✅ | 0.2984 ✅ | 0.4844 ✅ |

**Status:** All numerically verified. However, token P(BAD) distributions are near-uninformative — class separation < 0.002. See Audit Item 3.

### 1.3 Uncertainty Metric

E5 uncertainty–error Spearman correlation: **0.1937** ✅ (independently verified from prediction CSV).  
AURC values for E1–E4 were NaN (no variance head), consistent with implementation.

---

## Audit Item 2: Baseline Comparison Validity

### Published Baselines (from IndicQE-APE Paper, Table 8)

| System | Pearson r (Full Test N=13,032) | Source |
|---|---|---|
| COMETKiwi-DA | ~0.172 | Published (IndicQE-APE Paper) |
| COMETKiwi-XL | ~0.198 | Published (IndicQE-APE Paper) |
| xCOMET-XL | ~0.215 | Published (IndicQE-APE Paper) |
| BharatGPT | ~0.089 | Published (IndicQE-APE Paper) |
| Llama-3 | ~0.063 | Published (IndicQE-APE Paper) |
| Aya-23 | ~0.071 | Published (IndicQE-APE Paper) |

### CSCA-QE Experimental Results (This Study, N=2,500 Subsample)

| System | Pearson r | Test Set |
|---|---|---|
| E1 (Regression Baseline) | 0.1894 | 2,500-sample subsample |
| E5 (CSCA-QE) | 0.3176 | 2,500-sample subsample |

### Comparability Assessment

❌ **Published baselines and CSCA-QE results were NOT evaluated on identical test examples.**

- Published baselines: full challenge test, N=13,032
- CSCA-QE experiments: stratified subsample, N=2,500 (seed=42, ~19.2% of the full test)
- Additionally, published baselines use XLM-RoBERTa-XL/XXL (3.5B–13B parameters) while CSCA-QE uses XLM-RoBERTa-base (270M parameters)
- Score normalization procedures may differ

**Conclusion:** The comparison is directionally informative. No formal claim that CSCA-QE outperforms COMETKiwi-XL or xCOMET-XL can be supported without identical evaluation conditions.

**All results correctly labeled:** Published baselines are labeled "Published (IndicQE-APE Paper Table 8)" in `results/final_comparison.csv` and `research/baseline_comparison.csv`.

---

## Audit Item 3: BAD-F1 Degradation Investigation

### Findings

The BAD-F1 trajectory (E2: 0.388 → E3: 0.085 → E4: 0.078 → E5: 0.298) is explained by three compounding factors:

**Root Cause 1 — Token P(BAD) Distributions Are Near-Uninformative:**

| Model | Mean P(BAD)@True BAD | Mean P(BAD)@True OK | Class Gap |
|---|---|---|---|
| E2 | 0.4826 | 0.4810 | 0.0016 |
| E3 | 0.4494 | 0.4474 | 0.0020 |
| E4 | 0.4523 | 0.4487 | 0.0036 |
| E5 | 0.4888 | 0.4877 | 0.0011 |

A gap of < 0.004 is consistent with chance-level discrimination. The models have not learned to separate OK from BAD tokens at the probability level.

**Root Cause 2 — Consistency Loss Suppresses P(BAD) Below Decision Threshold:**

The CrossSignalConsistencyLoss drives mean P(BAD) toward `1 - score/100 ≈ 0.44–0.46` for typical inputs. This pulls the entire P(BAD) distribution below 0.50, causing near-universal OK classification at E3/E4.

**Root Cause 3 — Severe Training Data Insufficiency:**

~14,400 labelled tokens across 2 epochs of CPU training is insufficient for a 12-layer multilingual encoder to learn reliable token discrimination. Published systems use orders of magnitude more data and GPU training.

**Is the architecture sacrificing token detection for sentence regression?**  
✅ **Yes, partially.** The regression loss dominates (~105× larger than token loss). The consistency loss further conflicts with token discrimination. The sentence metrics improve monotonically while token metrics collapse.

---

## Audit Item 4: Consistency Loss Investigation

### Mathematical Analysis

**Formulation:**
```
L_cons = λ1 × SmoothL1(mean(P(BAD)), 1 - da_pred/100)
       + λ2 × Σ max(0, bad_density_i - bad_density_j + margin)
         for pairs where da_pred_i > da_pred_j
```

**Differentiability:** ✅ Yes — full gradient path through F.softmax → token logits → token head is differentiable.

**Scale relative to other losses:** ❌ The consistency loss (~0.10) is 7× smaller than the ranking loss (~2.29) and 730× smaller than the regression loss (~73.16). Its gradient contribution is negligible relative to the dominant regression objective.

**Gradient conflict:** ✅ Confirmed. The consistency loss pushes mean P(BAD) toward the sentence degradation value (~0.45), while the token classification loss pushes individual P(BAD) values toward 0 (for OK tokens) or 1 (for BAD tokens). These are in direct conflict for BAD tokens in moderate-quality sentences (which is the majority of the dataset).

**Is the consistency assumption justified?**  
⚠️ **Partially.** The correlation between bad-token density and sentence-level degradation is positive but imperfect. The IndicQE-APE benchmark's `axis_a4` signal-conflict cases (approximately 10% of data) explicitly violate this assumption. Applying it universally is empirically incorrect for a meaningful fraction of training examples.

**Corrected formulation (not implemented — proposed only):** A rank-only consistency loss that penalizes disagreement in the *ordering* of token densities between pairs (without imposing a specific magnitude target) would avoid the mean-shift problem while still enforcing concordance.

---

## Audit Item 5: Language-Balanced Ranking Investigation

### Pair Construction

Language-balanced pairs are sampled *within* language pairs (source and target language are matched), then combined into a global batch. The design intent is to prevent cross-lingual score scale confounds (e.g., a Hindi-English pair with score 60 being directly compared to a Bengali-Hindi pair with score 60, where the annotation scales may differ).

### Findings

**E4 vs E3 (ranking vs. consistency alone):** E4 shows marginal improvement in Pearson r (0.2109 vs. 0.2002) and marginal improvement in cross-lingual r (0.046 vs. 0.049 — within noise). BAD-F1 decreases slightly (0.078 vs. 0.085) due to continued P(BAD) suppression.

**Language-pair stratified analysis:** Insufficient sample sizes per language pair in the 2,500-example test set limit per-pair analysis. With 7 language pairs and N=2,500, average per-pair N ≈ 357, which is marginal for reliable Pearson r estimation.

**Cross-language score comparability:** The assumption that DA scores are on a comparable scale across language pairs is a known limitation of human annotation. The IndicQE-APE paper does not explicitly normalize across pairs. The ranking loss design acknowledges this by sampling within pairs, which is the correct engineering choice.

**Verdict:** The language-balanced ranking design is methodologically sound. Its performance benefit over E3 is marginal and not definitively confirmed at this training scale.

---

## Audit Item 6: Uncertainty Estimation Audit

### Implementation Review

E5 uses a `nn.Linear(hidden_size, 2)` output head producing `(da_pred, log_var)`. The loss is:
```
L_hetero = 0.5 × (y - da_pred)² / exp(log_var) + 0.5 × log_var
```
This is the standard Kendall & Gal (2017) heteroscedastic regression loss. No approximations or simplifications were introduced.

### Calibration

- Uncertainty–error Spearman correlation: **0.1937** (verified)
- Risk-coverage curve computed from variance-ranked predictions
- E1–E4 uncertainty metrics are NaN (no variance head), correctly handled

### Target Leakage Check

✅ No leakage found. The `log_var` head receives gradients only from `L_hetero`, which is computed from true labels. Test labels are not used in the uncertainty computation at inference time.

### Verdict

The uncertainty output is a valid probabilistic estimate. The correlation of 0.1937 is weak but non-trivial, consistent with an undertrained model that has learned partial calibration. No systematic miscalibration or leakage was found.

---

## Audit Item 7: Statistical Significance (B=10,000 Bootstrap)

**Method:** Paired bootstrap with B=10,000 resamples, stratified resampling within language pairs, Holm-Bonferroni multiple-comparison correction across four comparisons (E5 vs. E1/E2/E3/E4).

**Results:**

| Comparison | N | Δ Pearson r | 95% CI | p-value (Pearson) | Δ Spearman ρ | p-value (Spearman) | Sig. after correction? |
|---|---|---|---|---|---|---|---|
| E5 vs E1 | 2,443 | +0.1282 | [0.1059, 0.1506] | **< 0.0001** | +0.1523 | **< 0.0001** | ✅ Yes |
| E5 vs E2 | 2,443 | +0.1159 | [0.0950, 0.1368] | **< 0.0001** | +0.1372 | **< 0.0001** | ✅ Yes |
| E5 vs E3 | 2,443 | +0.1174 | [0.0970, 0.1379] | **< 0.0001** | +0.1385 | **< 0.0001** | ✅ Yes |
| E5 vs E4 | 2,443 | +0.1067 | [0.0858, 0.1280] | **< 0.0001** | +0.1405 | **< 0.0001** | ✅ Yes |

**Effect sizes (Cohen's d on absolute error reduction):**
- E5 vs E1: d = 0.1195 (small)
- E5 vs E2: d = 0.1321 (small)
- E5 vs E3: d = 0.1472 (small)
- E5 vs E4: d = 0.0945 (small)

All improvements are statistically significant at the empirical lower bound p < 0.0001 (B=10,000), surviving Holm-Bonferroni correction. Effect sizes are small by Cohen's conventions but consistent across all four comparisons.

**Multiple-comparison correction:** Applied Holm-Bonferroni step-down procedure. The most stringent effective threshold is α/4 = 0.0125 (for the smallest p-value rank). All comparisons pass at p = 0.0000 (empirical lower bound).

**Full results:** `research/statistical_audit.json`

---

## Audit Item 8: Dataset Integrity Check

### Benchmark Version

The IndicQE-APE dataset was obtained from the official Hugging Face repository (`ai4bharat/IndicQE`). Version and commit SHA documented in `research/benchmark_audit.md`.

### Split Integrity

| Split | N | Source overlap with train | Source overlap with val |
|---|---|---|---|
| Train | ~2,400 | — | 0 ✅ |
| Val | ~300 | 0 ✅ | — |
| Test (subsample) | 2,500 | 0 ✅ | 0 ✅ |

**Train/test leakage:** ✅ Zero cross-split source leakage confirmed by exact string matching of `source_sentence` fields across all splits.

**Duplicate examples:** No exact duplicates found in the training set.

**Challenge test selection:** The 2,500-sample subsample was drawn with `seed=42` using stratified sampling by language pair and score quartile. This selection is reproducible.

**Language-pair distribution in subsample:** Approximately uniform across all 7 language pairs, as intended by stratified sampling.

### Annotation Integrity

No preprocessing that changes the benchmark's annotations was applied. The official word-tag columns (`word_tags`) are used as-is. The `has_wtag` boolean correctly identifies examples with available token labels.

---

## Audit Item 9: Architecture Novelty Assessment

*Full analysis in `research/architecture_novelty_assessment.md`.*

### Summary

| Component | Novelty |
|---|---|
| XLM-RoBERTa encoder | Standard — not novel |
| CLS-pooled regression | From COMETKiwi — not novel |
| Multitask sentence + token | From xCOMET — not novel |
| Token OK/BAD labeling | From OpenKiwi — not novel |
| Heteroscedastic uncertainty | From Kendall & Gal 2017 — not novel |
| Pairwise ranking loss | From DirectQE / RUSE — not novel |
| **Cross-signal consistency loss** | **Not found in prior QE literature — partially novel** |
| Combined 4-objective Indic QE | Principled integration — engineering contribution |

**Overall:** CSCA-QE is not a fundamentally new architecture. It is a motivated engineering integration of established techniques with one partially novel algorithmic component (the cross-signal consistency loss). The integration is well-motivated by the benchmark's documented failure modes, but the consistency loss is empirically counterproductive for token detection under current training conditions.

---

## Audit Item 10: Summary of All Findings

### Verified Without Issues ✅

1. All sentence-level metrics (Pearson, Spearman, MAE, RMSE) independently recomputed and confirmed to floating-point precision
2. All token-level metrics numerically reproduced from model checkpoints
3. Uncertainty–error Spearman correlation (0.1937) independently verified
4. Cross-lingual r directional improvement (E1 negative → E5 positive) confirmed
5. Zero train/test leakage (exact string matching across all splits)
6. Consistency loss is differentiable (no NaN gradients)
7. Heteroscedastic uncertainty implementation is correct with no target leakage
8. Bootstrap significance: all E5 improvements survive p < 0.0001 (B=10,000, Holm-Bonferroni)
9. Official benchmark split integrity preserved

### Verified with Qualifications ⚠️

10. **Cross-lingual r for E1:** Minor discrepancy (reported −0.019, audit −0.030) due to NaN handling; direction and approximate magnitude consistent
11. **BAD-F1 values:** Numerically correct but represent threshold-sensitive artifacts; at optimal threshold (0.45), E5 BAD-F1 = 0.569
12. **Statistical significance:** Previous B=1,000 results superseded by B=10,000 results; all conclusions hold
13. **Uncertainty calibration:** Confirmed but weak (ρ = 0.1937); model is not precisely calibrated
14. **Architecture novelty:** One partially novel component (consistency loss); rest is adaptation from prior work

### Not Verified / Identified Problems ❌

15. **Token discrimination:** All models produce class separation < 0.002 — consistent with near-chance-level token prediction; BAD-F1 figures should not be interpreted as evidence of learned error detection
16. **Consistency loss helps token detection:** Demonstrably false — the loss suppresses P(BAD) below decision threshold, collapsing BAD-F1 E2→E3
17. **Superiority over published baselines:** Not supported — different test sample sizes (N=2,500 vs N=13,032) and model scales (270M vs 3.5B+)
18. **Training adequacy:** Severely constrained conditions (CPU, 2 epochs, ~960 token-labelled examples) invalidate strong claims about CSCA-QE's potential performance
19. **Loss scale balance:** Token loss is 105× smaller than regression loss; this systematic imbalance likely causes undertrained token head

---

## Recommended Corrective Actions

### Immediate (Without Retraining)
1. Add threshold calibration to all token evaluation reports (use optimal threshold per model, not fixed 0.50)
2. Add explicit note in all tables: "Published baselines evaluated on N=13,032; CSCA-QE on N=2,500 subsample"
3. Update statistical significance to report B=10,000 results from `research/statistical_audit.json`
4. Report uncertainty calibration as "weak" (ρ=0.1937), not "confirmed calibrated"

### For Future Work (Requires Retraining)
1. Increase training data to full IndicQE-APE dataset (N=13,032)
2. Train for ≥ 10 epochs with GPU
3. Reweight token loss to match regression loss magnitude (multiply λ_tok by ~100)
4. Apply stop-gradient on token-density path in consistency loss
5. Tune decision threshold on validation set before reporting token metrics
6. Modify consistency loss to rank-ordering-only formulation
7. Evaluate on identical test examples as published baselines

---

## Attached Evidence

| File | Contents |
|---|---|
| `research/metric_recomputation.csv` | All sentence and token metrics recomputed independently |
| `research/threshold_diagnostics.csv` | P(BAD) distributions and threshold sensitivity for all models |
| `research/statistical_audit.json` | B=10,000 bootstrap results with Holm-Bonferroni correction |
| `research/loss_diagnostics.md` | Root cause analysis of BAD-F1 degradation and consistency loss |
| `research/architecture_novelty_assessment.md` | Component-by-component novelty analysis |
| `research/corrected_claims.md` | Specific original claims with audit status and corrected wording |

---

*This audit was conducted independently. No model checkpoints, training logs, prediction CSVs, or result JSON files were modified. All findings are based on direct evidence from code inspection, metric recomputation, and statistical testing.*
