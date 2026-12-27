# Phase 1 Consolidated Technical Audit & Feasibility Report

**Project:** CSCA-QE → Proposed BA-CSQE (*Learning When to Trust Token-Level Evidence: Benefit-Aware Multitask Quality Estimation for Low-Resource Indic Languages*)  
**Date:** 2026-12-24  
**Environment:** Windows, Python `3.14.2`, PyTorch `2.14.1` (CPU-only; physical RTX 3050 4GB unused by current torch build), Transformers `5.21.0`, Scikit-learn `1.9.1`, SciPy `1.18.1`, Pandas `3.0.5`.

---

## Executive Summary & Final Verdict

| Criterion | Finding |
|---|---|
| **Final Recommendation** | **NO-GO** on BA-CSQE with the current MiniLM-L12 pipeline |
| **Baseline Reproduction** | **100% Exact** (`diff = 0.00000` on `val_sample` across all 4 v2.2 checkpoints) |
| **Critical Code Bugs Found** | **4 Critical/High** bugs explaining `E3` collapse (`0.388 → 0.085`), `Exp2` AUROC (`0.4807`), and `E1` `BAD-F1` (`0.1188`) |
| **Token Feature Incremental Value** | **None in RF/GBR** (`Model D vs B`: `ΔMAE = +0.027 / +0.048`, `p > 0.31`); token polarity **flips sign across seeds** |
| **Benefit Pilot vs Negative Controls** | `E7b` (`13.110` MAE) **fails** to beat no-token `E9b` (`13.127`, `p = 0.621`), shuffled-token `E10b` (`13.124`, `p = 0.268`), and loses to simple `Qs+length+LP` recalibration `E2b` (`12.772`, `p = 0.001`) |
| **Literature Novelty Risk** | **High collision** with *Regression with Multi-Expert Deferral* (Mao, Mohri, & Zhong, ICML 2024) |

---

## 1. Phase A & B: Project Audit & Critical Code Review

Full details in [project_audit.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/audit/project_audit.md) and [code_review.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/audit/code_review.md).

### Experiment Mapping
- **v1 (`E1–E5`):** `src/` + `configs/*.yaml` + `checkpoints/e{1..5}_*/best_model.pt` + `results/metrics/e{1..5}_*.json`. (Note: actually trained **2 epochs**, not 5 as misreported in `v22_comparison.csv`.)
- **v2 (`E6–E7`, `E8`):** `experiments/csca_qe_v2/` (`XLM-R-Base`, **3 epochs**). `E6`, `E7`, and `COMETKiwi` metrics/preds exist; `E8` has checkpoint only (no metrics/preds).
- **v2.1 (`A1–D`, ablations):** `experiments/csca_qe_v21/` (all checkpoints, metrics, and preds available).
- **v2.2 (`Exp1` s42/43/44, `Exp2` s42):** `experiments/csca_qe_v22/` (all available).

### Most Serious Implementation Bugs (Original Files Unmodified)
1. **Unmasked consistency on unannotated examples (`adaptive_consistency_v21.py:64-85`):** ~60% of training rows lack `wtag`. `denom.clamp(min=1e-6)` sets `bad_density = 0` (`mapped_density = 0.001`) for unannotated rows, pushing `da_pred_norm → 1.0` and corrupting concordance pairs.
2. **Dead concordance gradients & gate collapse (`adaptive_consistency_v21.py:89-97`):** With `stop_token_grad=True`, `mapped_density` is detached and `pair_mask = score_diff > 0.05` is boolean, so `loss_concordance` sends **zero gradient** to both `da_pred_norm` and `token_logits`—updating only `gate_param → -∞`.
3. **Heteroscedastic NLL variance collapse (`model_v22.py:160-163`):** `log_var` collapses toward `-5.0` on `[0,1]` targets (`avg_loss → -36.76`), amplifying outlier gradients ~148×, collapsing `Exp2` Token AUROC (`0.5774 → 0.4807`), and inverting uncertainty (`Unc Spearman = -0.0494`).
4. **Threshold boundary artifact (`evaluate_v22.py:89`):** Searching `[0.25, 0.70]` hits `0.25` in all 4 runs, labeling 83.5% of tokens BAD in `Exp2` (`BAD-F1 = 0.5304` despite `AUROC = 0.4807`, vs `0.00025` at `th = 0.50`).
5. **Untrained token head in `E1` (`src/model.py:48-55`, `src/evaluate.py:61-75`):** `E1` (`token_weight=0`) instantiates and evaluates an untrained `token_head`, producing its spurious `BAD-F1 = 0.1188`.
6. **Two-way consistency collapse in `E3` (`src/consistency_loss.py:33-78`):** Un-detached `p_bar` is pulled toward `1 - 0.761 = 0.239`, crushing `recall_bad` from `0.3419 → 0.0462` (`BAD-F1: 0.3880 → 0.0850`).

---

## 2. Phase C: Dataset Verification (`surrey-nlp/IndicQE-APE`)

Full details in [dataset_audit.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/audit/dataset_audit.md).
- **Why 2,400 training rows?** Intentional stratified subsample (`src/preprocessing.py:13, 37-55`) from `data/raw/train.parquet` (`87,253` rows, `72,806` valid DA, `8,761` `wtag`), keeping up to 240 rows per `(language_pair, has_wtag)` stratum for CPU feasibility.
- **Schema:** All 48 columns (including all 15 requested fields) exist in all splits, though `mqm_spans` has 0 non-null entries.
- **Leakage:** **0** UID or source-sentence overlap across `train` / `val` / `test`. Internal duplicate sources exist in `val` (`3,081` rows, `2,956` unique sources) and `test` (`10,032` rows, `9,624` unique sources).
- **Distribution Shift:** Word-level BAD prevalence jumps from `19.62%` (raw train) / `25.93%` (val) to **`38.31%`** in `test.parquet`.
- **A4 Conflict Counts (`test.parquet`):** `en-hi` (`381`), `en-mr` (`349`), `en-ta` (`375`), `en-ml` (`34`) → **1,139 total**, matching published counts exactly. **Confound alert:** `en-hi/mr/ta` are ~99% `"scored badly, barely edited"` (`1,095`), whereas `en-ml` is 100% `"scored well, error-dense"` (`34`).

---

## 3. Phase D: Baseline Reproduction

Results saved in [baseline_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/results/baseline_results.csv) and [baseline_predictions.parquet](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/predictions/baseline_predictions.parquet).

| System | Source Type | Split | N (DA) | Pearson r | Spearman ρ | MAE (Raw / Cal) | Word AUROC | Subword AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v22_exp1_s42` | **Reproduced ckpt** | `val_sample_1000` | 992 | **0.3966** | 0.3669 | 13.44 / — | — | — |
| `v22_exp1_s42` | **Reproduced ckpt** | `val_full_3081` | 3,050 | **0.3519** | 0.3491 | 13.76 / 13.74 | **0.6026** | 0.5978 |
| `v22_exp1_s43` | **Reproduced ckpt** | `val_full_3081` | 3,050 | 0.3838 | 0.3807 | 14.13 / 13.71 | 0.6078 | 0.5928 |
| `v22_exp1_s44` | **Reproduced ckpt** | `val_full_3081` | 3,050 | 0.4295 | 0.4081 | 13.61 / 13.31 | **0.5240** | 0.5364 |
| `v22_exp2_s42` | **Reproduced ckpt** | `val_full_3081` | 3,050 | 0.3693 | 0.3636 | 13.91 / 13.53 | 0.5709 | 0.5612 |
| `v22_exp1_s42` | Saved JSON / Recomputed CSV | `challenge_2500_slice` | 2,443 | 0.2708 | 0.2785 | 18.48 / 17.42 | — | 0.5774 |
| `v22_exp1` (3-seed) | Reported paper | `challenge_2500_slice` | 2,443 | 0.2956 ± 0.0221 | 0.2900 ± 0.0112 | — / 17.25 ± 0.19 | — | 0.5525 ± 0.0254 |
| `v22_exp2_s42` | Saved JSON / Reported | `challenge_2500_slice` | 2,443 | 0.1971 | 0.2048 | 19.29 / 17.72 | — | 0.4807 |
| `XLM-R E7` | Saved JSON | `challenge_2500_slice` | 2,443 | 0.3561 | 0.3630 | 18.60 / — | — | — |
| `COMETKiwi` | Saved JSON | `challenge_2500_slice` | 2,443 | 0.6698 | 0.6738 | 15.30 / — | — | — |

---

## 4. Phases E, F, G: Token Usefulness, Oracle, & Benefit Pilot

Full tables in [feasibility_report.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/reports/feasibility_report.md), [token_model_comparison.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/results/token_model_comparison.csv), [oracle_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/results/oracle_results.csv), [benefit_pilot_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/results/benefit_pilot_results.csv), and [statistical_tests.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/results/statistical_tests.csv).

1. **Token Usefulness (Phase E):** `mean_bad_prob` (`s42`) has `partial_r(DA | Qs, LP) = -0.0322` (`p = 0.0756`), and flips sign across seeds (`s42: -0.0783`, `s43: +0.2850`, `s44: -0.3923`). On 5-fold source-grouped CV, `Model B` (`Qs + length + LP`, **no tokens**) achieves `MAE = 11.960`, `r = 0.5523` (GBR), whereas adding all 22 token features (`Model D`) gives `MAE = 12.008`, `r = 0.5461` (`ΔMAE = +0.0479`, `p = 0.313`).
2. **Oracle Analysis (Phase F):** `token_only Ridge` has `orig_MAE = 13.7641`, `always_corr = 13.6527`, `oracle = 11.6022` (`gain = 2.0505`). However, a **token-free affine control** (`sent_only_affine`) produces `gain = 2.0262`, showing the ~2.0 MAE gap is a noise-variance artifact.
3. **Benefit Pilot (Phase G, 3-Seed Nested Source-Grouped CV):**
   - `E7b` (`Benefit GBR`, `13.110 ± 0.032`) beats `E1` (`13.764`), `E2` (`13.746`), `E3` (`13.555`), `E4` (`13.652`), and `E5` (`13.375`), cutting harmful corrections from `48.8%` to `20.8%`.
   - **Critical Failure on Controls:** `E7b` (`13.110`) does **not** beat `E9b` (no-token benefit: `13.127`, `p = 0.621`) or `E10b` (shuffled-token benefit: `13.124`, `p = 0.268`), and **loses** to simple non-token recalibration `E2b` (`12.772 ± 0.019`, `r = 0.4848`, `p = 0.001`).

### Diagnostic Figures
- [token_correlation_heatmap.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/figures/token_correlation_heatmap.png)
- [benefit_distribution.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/figures/benefit_distribution.png)
- [oracle_comparison.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/figures/oracle_comparison.png)
- [per_language_analysis.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/figures/per_language_analysis.png)
- [prediction_error_analysis.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/figures/prediction_error_analysis.png)

---

## 5. Literature Novelty & Phase 11 Benchmark Readiness

- **Literature Audit ([literature_review.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/reports/literature_review.md)):** Two-stage benefit estimation between `Qs` and `Qc` is mathematically a special case of *Regression with Multi-Expert Deferral* (Mao, Mohri, & Zhong, ICML 2024). Without strong, seed-consistent token-level gains that pass `E9`/`E10`/`E2b` controls, the contribution lacks both empirical support and algorithmic novelty.
- **Locked Benchmark Script:** [evaluate_conflict.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v3/scripts/evaluate_conflict.py) is prepared for all required IndicQE-APE test slices (`9,730` Indic test, `1,139` A4, matched controls, separate arms, excluding Malayalam, `2,443` legacy slice) and guarded with `--confirm-final-eval` so final test labels were never used for tuning.
