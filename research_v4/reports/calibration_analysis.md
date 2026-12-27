# Phase 2: Calibration Analysis (`C0–C14` & Leave-One-Language-Out)

**Dataset:** `data/processed/val.parquet` (`3,050` valid DA rows across `2,955` unique normalized source sentences, 6 `en-X` language pairs).  
**Protocol:** Identical 5-fold `GroupKFold` by normalized `source`. All scalers, encoders, means/medians, affine fits, and regressors fit strictly on training folds. **No** comparison against test-set numbers.

---

## 1. Complete `C0–C14` Comparison ([calibration_comparison.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/calibration_comparison.csv))

| Model | MAE | RMSE | Pooled r | Pooled ρ | Macro r | Within-LP Centered r | Pred Std | Slope / Intercept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_global_mean` | 14.585 | 18.166 | -0.033 | -0.029 | -0.033 | -0.030 | 0.15 | — |
| `C1_global_median` | 14.522 | 18.237 | -0.028 | -0.025 | -0.036 | -0.030 | 0.19 | — |
| `C2_lp_mean` | 14.050 | 17.279 | 0.308 | 0.305 | -0.079 | -0.077 | 5.70 | 0.98 / 1.30 |
| `C3_lp_median` | 13.824 | 17.664 | 0.283 | 0.300 | -0.044 | -0.045 | 6.00 | 0.86 / 7.79 |
| **`C4_len_only_ridge`** *(No Qs, No LP)* | 13.730 | 17.181 | 0.325 | 0.307 | 0.319 | 0.323 | 6.24 | 0.94 / 3.95 |
| **`C4_len_only_gbr`** *(No Qs, No LP)* | **12.999** | **16.482** | **0.420** | **0.379** | **0.386** | **0.406** | 7.64 | 1.00 / 0.18 |
| `C5_lp_len_ridge` *(No Qs)* | 13.209 | 16.301 | 0.441 | 0.441 | 0.322 | 0.328 | 8.16 | 0.98 / 1.31 |
| **`C5_lp_len_gbr`** *(No Qs)* | **12.311** | **15.444** | **0.528** | **0.512** | **0.411** | **0.448** | 8.87 | 1.08 / -5.69 |
| `C6_orig_Qs` *(Raw MiniLM-L12)* | 13.764 | 17.647 | 0.352 | 0.349 | 0.277 | 0.301 | 8.41 | 0.76 / 13.80 |
| `C7_global_affine_Qs` | 13.747 | 17.008 | 0.351 | 0.348 | 0.275 | 0.300 | 6.39 | 1.00 / 0.27 |
| `C8_per_lp_affine_Qs` | 13.114 | 16.409 | 0.429 | 0.437 | 0.233 | 0.309 | 7.96 | 0.98 / 1.58 |
| `C9_Qs_lp_ridge` | 13.295 | 16.486 | 0.420 | 0.431 | 0.270 | 0.294 | 7.64 | 1.00 / 0.21 |
| `C10_Qs_len_gbr` | 12.657 | 15.998 | 0.473 | 0.439 | 0.418 | 0.442 | 8.48 | 1.01 / -0.91 |
| `C11_Qs_len_lp_ridge` | 12.803 | 15.929 | 0.480 | 0.477 | 0.368 | 0.384 | 8.87 | 0.98 / 1.18 |
| **`C11_Qs_len_lp_gbr`** | **12.062** | **15.188** | **0.550** | **0.535** | **0.436** | **0.477** | 9.22 | 1.08 / -5.91 |
| `C12_Qs_tok_gbr` | 13.537 | 16.871 | 0.370 | 0.352 | 0.283 | 0.318 | 6.99 | 0.96 / 2.63 |
| `C13_Qs_tok_len_lp_gbr` | 12.042 | 15.187 | 0.550 | 0.538 | 0.436 | 0.479 | 9.18 | 1.09 / -6.30 |
| `C14_hier_partial_pool` | 13.117 | 16.406 | 0.429 | 0.437 | 0.242 | 0.309 | 7.81 | 1.00 / 0.16 |

---

## 2. Decomposition: Where Does the `12.77 → 12.06` MAE Gain Come From?

Using paired source-grouped bootstrap (`B = 2,000`, Holm-Bonferroni corrected, [statistical_tests.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/statistical_tests.csv)):

1. **Global score scale (`C7` vs `C6`):** Negligible (`ΔMAE = -0.0173`, `p_holm = 0.864`).
2. **Language-specific offsets (`C8` / `C9` vs `C7`):** Significant (`ΔMAE = -0.6325`, `95% CI [-0.785, -0.478]`, `p_holm < 0.001`), lifting `Pooled r` (`0.351 → 0.429`) while leaving `within_lp_centered_r` flat (`0.300 → 0.309`).
3. **Exploiting sentence-length patterns (`C10` / `C11` vs `C9`):** Huge effect (`ΔMAE = -0.4922`, `p_holm < 0.001` for Ridge; `-1.0878` for GBR), driving `within_lp_centered_r` from `0.301 → 0.477`!
4. **Even WITHOUT the transformer (`C4_len_only_gbr`, `C5_lp_len_gbr`):**
   - **Length alone (`C4_len_only_gbr`) beats the 118M MiniLM-L12 transformer (`C6`)** on every metric (`MAE 13.00 vs 13.76`, `Pooled r 0.420 vs 0.352`, `Macro r 0.386 vs 0.277`, `within-LP r 0.406 vs 0.301`).
   - Adding MiniLM `Qs` on top of `C5_lp_len_gbr` (`C11` vs `C5`) yields only `ΔMAE = -0.2498` (`p_holm = 0.005`) and `Δr = +0.0223`.
5. **Token features (`C13` vs `C11`):** Zero significant gain (`ΔMAE = -0.0195`, `p_holm = 1.000` for GBR; `-0.0671`, `p_holm = 0.364` for Ridge).
6. **Hierarchical partial-pooling (`C14` vs `C8`):** Identical (`ΔMAE = +0.0030`, `p_holm = 1.000`) because each of the 6 seen LPs has `n ≥ 334` rows.
7. **Validation leakage?** Not from fold leakage (all fits are strictly out-of-fold by normalized source). Only the minor prior checkpoint selection on a 1,000-row val subset applies to `Qs` itself—which `C4`/`C5` do not even use!

---

## 3. Leave-One-Language-Out (LOLO) Generalization ([lolo_calibration.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/lolo_calibration.csv))

| Model (Unseen LP Fallback) | Mean LOLO MAE | Mean LOLO Pearson r |
|---|---:|---:|
| `LOLO_C6_orig_Qs` | 14.247 | 0.277 |
| `LOLO_C7_global_affine` | 14.313 | 0.277 |
| `LOLO_C14_hier_fallback` | 14.337 | 0.277 |
| `LOLO_C10_Qs_len_ridge` | 14.185 | 0.356 |
| `LOLO_C11_Qs_len_lp_ridge` | **13.975** | 0.366 |
| `LOLO_C5_len_lp_gbr` | 14.034 | 0.363 |
| `LOLO_C11_Qs_len_lp_gbr` | 14.177 | **0.381** |

When a language pair is **unseen**, LP-specific offset gains vanish (`14.31–14.34` MAE), while length features still transfer (`r: 0.277 → 0.381`).
