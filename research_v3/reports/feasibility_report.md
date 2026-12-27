# Phase E–G Experimental Feasibility Report

**Scope:** Exploratory source-grouped cross-fitted pilot on `data/processed/val.parquet` (`3,050` valid DA rows, `2,956` unique source sentences) using reproduced `v22_exp1_attn_focal_s42` predictions.  
**Important Limitation:** Because a 1,000-row subset of `val.parquet` was previously used for checkpoint selection and calibration of `v22_exp1_attn_focal_s42`, these results are **exploratory pilot evidence**, not independent confirmatory proof.

---

## 1. Phase D: Baseline Reproduction Summary

All four saved `csca_qe_v22` checkpoints reproduced to **0.00000** difference against their saved `best_val_r` on their respective 1,000-row validation samples:
- `v22_exp1_attn_focal_s42`: `val_sample (1000)` `r = 0.3966` (diff `0.00000`); `full_val (3050)` `r = 0.3519`, `ρ = 0.3491`, `MAE_raw = 13.76`, `Word AUROC = 0.6026`, `Subword AUROC = 0.5978` (`n_words = 12,697`, `n_subwords = 23,578`).
- `v22_exp1_attn_focal_s43`: `val_sample` `r = 0.3952` (diff `0.00000`); `full_val` `r = 0.3838`, `Word AUROC = 0.6078`.
- `v22_exp1_attn_focal_s44`: `val_sample` `r = 0.4315` (diff `0.00000`); `full_val` `r = 0.4295`, `Word AUROC = 0.5240`.
- `v22_exp2_full_csca_s42`: `val_sample` `r = 0.3927` (diff `0.00000`); `full_val` `r = 0.3693`, `Word AUROC = 0.5709`.

Truncated sequences (`max_length = 128`): `205 / 3,081` (`6.65%`) on validation.

---

## 2. Phase E: Token Feature Usefulness

### Univariate & Partial Correlations (Controlling for `Qs` + `language_pair`)
- `mean_bad_prob` (s42): `r_DA = -0.0783` (`p = 1.48e-5`), **`partial_r(DA | Qs, LP) = -0.0322` (`p = 0.0756`, not significant at α=0.05)**.
- **Cross-seed polarity instability:** `mean_bad_prob` correlation with human DA **flips sign across seeds**:
  - `s42`: `r_DA = -0.0783` (`partial_r = -0.0322`)
  - `s43`: `r_DA = +0.2850` (`partial_r = +0.1104`)
  - `s44`: `r_DA = -0.3923` (`partial_r = -0.2829`)
  This demonstrates that MiniLM-L12's 2-epoch token probabilities (`0.445 ± 0.023`) are dominated by seed-dependent representation drift rather than reliable word-level error density.
- Strongest `partial_r(DA | Qs, LP)` features in s42: `src_mt_subword_ratio` (`-0.2144`), `src_mt_word_ratio` (`-0.1300`), `std_bad_prob` (`-0.0988`), `src_subword_len` (`-0.0901`), `pred_bad_ratio_50` (`-0.0703`).

### Held-Out Model A / B / C / D Comparison (5-Fold Source-Grouped CV, N = 3,050)

| Model | Ridge MAE / r | RF MAE / r | GBR MAE / r | GBR Macro-r |
|---|---:|---:|---:|---:|
| **A:** `Qs` only | 13.748 / 0.3494 | 13.732 / 0.3444 | 13.738 / 0.3469 | 0.2743 |
| **B:** `Qs + length + LP` | 12.786 / 0.4827 | **11.972 / 0.5431** | **11.960 / 0.5523** | **0.4379** |
| **C:** `Qs + token` | 13.661 / 0.3615 | 13.585 / 0.3578 | 13.584 / 0.3637 | 0.2787 |
| **D:** `Qs + length + LP + token` | **12.686 / 0.4897** | 11.999 / 0.5380 | 12.008 / 0.5461 | 0.4287 |

**Paired Source-Grouped Bootstrap (`B = 2,000`, D vs B):**
- Ridge: `ΔMAE = -0.1000` (`[-0.1774, -0.0167]`, `p = 0.017`), `Δr = +0.0070` (`p = 0.101`).
- RF: `ΔMAE = +0.0271` (`p = 0.569`), `Δr = -0.0051` (`p = 0.266`) — token features **do not help**.
- GBR: `ΔMAE = +0.0479` (`p = 0.313`), `Δr = -0.0062` (`p = 0.208`) — token features **do not help**.
- **Top GBR Permutation Importance (Model D):** `language_pair` (`1.3645`), `src_mt_subword_ratio` (`1.2150`), `raw_pred_score` (`0.7603`), `std_bad_prob` (`0.3132`), `mt_subword_per_word` (`0.2451`).

> **Phase E Conclusion:** Over 90% of the held-out gain comes from `language_pair` and length/subword-ratio recalibration (`Model B`). Adding all 22 token features on top of `B` yields **zero** improvement in RF/GBR and only `0.10` MAE in Ridge.

---

## 3. Phase F: Oracle Feasibility Analysis (Diagnostic Upper Bound Only)

| Corrector (`5-fold OOF`) | Orig MAE | Always-Corr MAE | Oracle MAE (UB)* | Gain vs Stronger Base | % Beneficial / % Harmful |
|---|---:|---:|---:|---:|---:|
| `token_only` Ridge | 13.7641 | 13.6527 | 11.6022 | **2.0505** | 51.51% / 48.49% |
| `token_only` RF | 13.7641 | 13.5456 | 11.3085 | 2.2372 | 52.69% / 47.31% |
| `token_only` GBR | 13.7641 | 13.5741 | 11.4459 | 2.1283 | 52.33% / 47.67% |
| `token_len_lp` Ridge | 13.7641 | 12.7899 | 10.7020 | 2.0879 | 54.89% / 45.11% |
| *Control:* `sent_only_affine` Ridge (no tokens) | 13.7641 | 13.7456 | 11.7195 | **2.0262** | 49.84% / 50.16% |
| *Control:* `sent_len_lp` Ridge (no tokens) | 13.7641 | 12.8341 | 10.7921 | 2.0421 | 54.75% / 45.25% |

> **Phase F Conclusion:** While `token_only Ridge` shows a `2.0505` MAE oracle gap (`51.5%` beneficial / `48.5%` harmful), the **no-token affine control** shows virtually the exact same `2.0262` MAE oracle gap (`49.8% / 50.2%`). This proves the ~2.0 MAE oracle gap is largely a statistical variance artifact of `min(|Y-Qs|, |Y-Qc|)` rather than token-specific error localization.

---

## 4. Phase G: Learnability Pilot (3-Seed Nested Source-Grouped Cross-Fitting)

| Method | 3-Seed MAE | 3-Seed Pearson r | 3-Seed Macro-r | Harmful % | Sel Acc % |
|---|---:|---:|---:|---:|---:|
| `E1`: Original `Qs` | 13.764 ± 0.000 | 0.3519 ± 0.0000 | 0.2767 ± 0.0000 | 0.0% | — |
| `E2`: Sentence-only recalibration | 13.746 ± 0.007 | 0.3505 ± 0.0013 | 0.2755 ± 0.0009 | 50.3% | — |
| **`E2b`: Sent + Len + LP recalibration (No Tokens)** | **12.772 ± 0.019** | **0.4848 ± 0.0023** | **0.3739 ± 0.0028** | 45.4% | — |
| `E3`: Fixed weighted fusion | 13.555 ± 0.005 | 0.3624 ± 0.0007 | 0.2809 ± 0.0005 | 46.7% | — |
| `E4`: Always apply `Qc` | 13.652 ± 0.009 | 0.3637 ± 0.0014 | 0.2783 ± 0.0011 | 48.8% | — |
| `E5`: Learned sigmoid fusion | 13.375 ± 0.008 | 0.3855 ± 0.0012 | 0.2961 ± 0.0010 | 46.4% | — |
| `E6`: Binary LogReg selection | 13.184 ± 0.017 | 0.4097 ± 0.0036 | 0.2953 ± 0.0041 | 20.6% | 60.3% |
| `E7a`: Benefit Ridge | 13.169 ± 0.022 | 0.4110 ± 0.0027 | 0.2964 ± 0.0034 | 19.5% | 60.1% |
| `E7b`: Benefit GBR | 13.110 ± 0.032 | 0.4187 ± 0.0036 | 0.3065 ± 0.0028 | 20.8% | 61.3% |
| `E7c`: Benefit MLP | 13.116 ± 0.024 | 0.4151 ± 0.0017 | 0.3031 ± 0.0019 | 18.5% | 61.5% |
| `E9a`: Benefit Ridge **WITHOUT tokens** | 13.166 ± 0.027 | 0.4125 ± 0.0036 | 0.2966 ± 0.0032 | 19.2% | 60.3% |
| `E9b`: Benefit GBR **WITHOUT tokens** | 13.127 ± 0.035 | 0.4158 ± 0.0044 | 0.3011 ± 0.0052 | 21.3% | 61.1% |
| `E10a`: Benefit Ridge **SHUFFLED tokens** | 13.166 ± 0.017 | 0.4115 ± 0.0026 | 0.2960 ± 0.0024 | 19.2% | 60.1% |
| `E10b`: Benefit GBR **SHUFFLED tokens** | 13.124 ± 0.023 | 0.4174 ± 0.0020 | 0.3031 ± 0.0024 | 21.4% | 61.0% |
| `E8`: Oracle (Diagnostic Upper Bound)* | 11.607 ± 0.005 | 0.5515 ± 0.0006 | 0.4843 ± 0.0004 | 0.0% | 100.0% |

### Key Statistical Tests (`B = 2,000` Paired Source-Grouped Bootstrap, Seed 42)
- `E7b_benefit_gbr` vs `E5_sigmoid_fusion`: `ΔMAE = -0.276` (`p < 0.0001`), `Δr = +0.0353` (`p < 0.0001`).
- **`E7b_benefit_gbr` vs `E9b_benefit_gbr_notok`**: `ΔMAE = -0.014` (`[-0.070, +0.040]`, **`p = 0.621`**) — **NOT SIGNIFICANT**.
- **`E7b_benefit_gbr` vs `E10b_benefit_gbr_shuffled`**: `ΔMAE = -0.037` (`[-0.100, +0.029]`, **`p = 0.268`**) — **NOT SIGNIFICANT**.
- **`E7b_benefit_gbr` vs `E2b_sent_len_lp_recal`**: `ΔMAE = +0.334` (`[+0.149, +0.526]`, **`p = 0.001`**) — **NON-TOKEN RECALIBRATION IS SIGNIFICANTLY BETTER**.
