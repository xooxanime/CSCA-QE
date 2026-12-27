# Phase 2 Consolidated Report: Causal Diagnostics, Calibration Analysis & Research Opportunity Validation

**Workspace:** `research_v4/` (non-destructive; all original files untouched)  
**Date:** 2026-12-25  
**Scope:** Strictly exploratory/diagnostic on `val.parquet` (`3,050` valid DA, `2,955` unique normalized sources) and `train.parquet` (`87,253` raw / `2,400` subsampled). Official `test.parquet` labels were **not** used for tuning or model selection.

---

## 1. Executive Summary of Causal Findings

1. **Why did `Qs + length + language_pair` achieve `MAE = 12.77` (Ridge) / `12.06` (GBR)?**  
   Because **length and language-pair offsets carry almost all the signal**, not the MiniLM transformer! In fact, **length alone (`C4_len_only_gbr`, `MAE = 12.999, r = 0.420`) beats the 118M MiniLM-L12 model (`C6_orig_Qs`, `MAE = 13.764, r = 0.352`)** across every metric.
2. **Severe Shortcut Learning in Both MiniLM and XLM-R-Base E7:**  
   When evaluated on **length-matched mismatched `(source, mt)` pairs** (`Condition F`), **MiniLM-L12** achieves `PairAcc = 0.406` (`r_orig = 0.933`) and **XLM-R-Base E7** achieves `PairAcc = 0.492` (`r_orig = 0.827`)—both at or below random 50/50 guessing!
3. **Token Head Polarity Instability:**  
   Across MiniLM seeds `42, 43, 44`, word-level `P(BAD)` correlation with human DA **flips sign** (`-0.078`, `+0.285`, `-0.392`), and `s43` vs `s44` word probabilities are **negatively correlated** (`r = -0.141`, `kappa = -0.224`) despite `sent_r = +0.840`.
4. **All 7 Implementation Bugs Verified by Executable Unit Tests (`7/7 OK`):**  
   Confirmed mixed-batch missing-label pollution, zero concordance gradient on `da_pred_norm`, unbounded gate collapse, actual saved `Exp2` `log_var` collapse (`mean < -3.5`), `0.25` threshold boundary inflation, untrained `E1` token head evaluation, and 100% consistent word-subword alignment.
5. **Systematic Missing-Supervision Selection Bias (`p < 1e-100`):**  
   `wtag` is 0% in `en-gu`/`en-te`, comes exclusively from `alope-rl` in `raw_train` (`10.04%`), and has `10–13` points lower human DA than unlabeled segments.

---

## 2. Direct Answers to the 11 Final Decision Questions

1. **Why did simple recalibration achieve `MAE 12.772`?**  
   Three cumulative effects in 5-fold source-grouped CV ([calibration_comparison.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/calibration_comparison.csv)): global affine scaling contributed almost nothing (`13.764 → 13.747`, `p = 0.864`), per-LP offsets reduced MAE by `-0.63` (`13.747 → 13.114`), and **length/subword-ratio features** reduced MAE further to `12.803` (Ridge) / `12.062` (GBR), lifting `within_lp_centered_r` from `0.301 → 0.477`.
2. **Does it improve within-language translation quality prediction?**  
   Yes (`within_lp_centered_r`: `0.301 → 0.384` Ridge / `0.477` GBR), **but** `C4_len_only_gbr` alone already achieves `within_lp_centered_r = 0.406`, showing that most of the within-language gain comes from exploiting target/source length patterns rather than better semantic translation scoring.
3. **How much performance can be achieved without using the transformer prediction?**  
   - **Length only (`C4_len_only_gbr`):** `MAE = 12.999`, `Pooled r = 0.420`, `Macro r = 0.386`, `within-LP r = 0.406` (beats MiniLM `C6`!).
   - **Length + LP (`C5_lp_len_gbr`):** `MAE = 12.311`, `Pooled r = 0.528`, `Macro r = 0.411`, `within-LP r = 0.448`.
4. **How sensitive is the model to incorrect source-translation alignment?**  
   **Barely sensitive once length is controlled** ([bilingual_sensitivity_probes.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/bilingual_sensitivity_probes.csv)): on length-matched wrong MTs (`Condition F`), `PairAcc(Q_orig > Q_mismatched)` is **`0.406`** for MiniLM v2.2 Exp1 and **`0.492`** for XLM-R-Base E7.
5. **Are token predictions genuinely unstable across seeds?**  
   **Yes.** `s43` vs `s44` word-level `P(BAD)` correlation is `-0.1413` (`kappa@median = -0.2236`), and segment `mean_bad_prob` vs DA flips from `+0.285` (`s43`) to `-0.392` (`s44`).
6. **Which implementation bugs are experimentally verified?**  
   All 7 tested in [test_bugs_and_fixes.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/tests/test_bugs_and_fixes.py) passed: mixed-batch unannotated consistency pollution, zero concordance gradient to `da_pred_norm`, unbounded gate collapse, `Exp2` `log_var` collapse, `0.25` threshold boundary artifact, and untrained `E1` token head evaluation.
7. **Which previous causal explanations remain unverified?**  
   Whether fixing `R3–R6` (`masking + differentiable concordance + bounded/fixed gate`) actually improves sentence or token QE on a converged model, and whether a stronger GPU-trained backbone (e.g., XLM-R-Large / InfoXLM) passes the length-matched bilingual sensitivity test (`Condition F`).
8. **Is missing supervision systematically biased?**  
   **Yes.** `wtag` is `0%` in `en-gu`/`en-te`, sourced solely from `alope-rl` in `raw_train`, and has `10–13` points lower human DA (`p < 1e-100`).
9. **Which direction offers the strongest evidence for a publishable research contribution?**  
   **Direction B: Shortcut Learning, Length Confounding, and Debiased/Hierarchical Calibration in Low-Resource Indic MTQE.**
10. **What is the smallest controlled training experiment we should perform next?**  
    Before any `R1–R8` consistency retraining, run a **lightweight contrastive length-matched debiasing probe** (or `R1` vs `R5` on GPU with `Condition F` bilingual-sensitivity tracking) on `processed/train.parquet` (`2,400` rows) to test whether explicit length-matched negative pairs `(source, wrong_mt_same_len)` force the encoder to learn bilingual adequacy (`PairAcc > 0.75`) instead of source/length shortcuts.
11. **Ranking & Decisions ([novelty_decision.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/reports/novelty_decision.md)):**
    - **Rank 1 — Direction B (Shortcut Learning, Length Confounding & Debiased Calibration):** **GO / MODIFY** (recommended primary direction).
    - **Rank 2 — Direction A (Missing-Label-Aware Multitask QE):** **MODIFY** (necessary engineering fix `R1–R8`, not standalone novelty).
    - **Rank 3 — Direction C (Token Instability under Sparse Supervision):** **NO-GO** as a standalone paper.

---

## 3. Generated Figures (`research_v4/figures/`)
- [calibration_comparison.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/calibration_comparison.png)
- [per_language_calibration.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/per_language_calibration.png)
- [seed_stability.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/seed_stability.png)
- [shortcut_bilingual_probes.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/shortcut_bilingual_probes.png)
- [gradient_and_uncertainty_diagnostics.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/gradient_and_uncertainty_diagnostics.png)
- [missing_annotation_distributions.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/figures/missing_annotation_distributions.png)
