# Empirical Evidence Audit — CSCA-QE Repository (Section 6)

**Scope:** Independent audit of existing splits, checkpoints, predictions, calibration, and leakage checks across CSCA-QE v1 (`E1`–`E5`), v2 (`E6`), v2.1 (`V21-A1`–`D`), v2.2 (`v22_exp1` 3 seeds, `v22_exp2`), `C2`, and `CF-QE` validation. **Zero models modified or retrained.**

---

## 1. Dataset Splits, Sample Counts, and Missing Labels

| Split File | Total Rows | Language Pairs | `da_mean` Missing (`NaN`) | Valid `da_mean` | Key Auxiliary Columns |
|---|---:|---|---:|---:|---|
| `data/processed/train.parquet` | 2,400 | 6 (`en-gu/hi/ml/mr/ta/te`) | 233 | 2,167 | `da_z_mean`, `da_std`, `n_annotators`, `wtag`, `mqm_score`, `sig_bad_density` |
| `data/processed/val.parquet` | 3,081 | 6 (`en-gu/hi/ml/mr/ta/te`) | 31 | 3,050 | Same schema |
| `data/processed/test.parquet` | 10,032 | 6 (`en-gu/hi/ml/mr/ta/te`) | 302 | 9,730 | Same schema |
| `data/processed/challenge.parquet` | 13,032 | 9 (`6 en-X` + `et-en`, `ne-en`, `si-en`) | 302 | 12,730 | `X-en` has `da_mean`, `da_std`; `da_z_mean` is `NaN` for some rows |
| **Common Eval Subset (`Full2443`)** | 2,500 ref UIDs | 9 (`1,867 en-X` + `576 X-en`) | 57 | **2,443** | Matched against `results/predictions/e1_regression_preds.csv` |
| **Challenge Probe (`Probe300`)** | 300 | 9 (`226 en-X` + `74 X-en`) | 0 | **300** | `df_valid.sample(n=300, random_state=42)` |

### Data Leakage Audit
- `train.parquet` contains **only `en-X` (6 Indic target directions)**; `et-en`, `ne-en`, and `si-en` (`X-en`) appear **only in `challenge.parquet`**, confirming zero target-direction label leakage for `X-en` evaluation.
- `Full2443` and `Probe300` share identical UIDs across all evaluated models (`E1`–`E5`, `E6`, `v22_exp1` s42–s44, `v22_exp2`, `COMETKiwi`).

---

## 2. Historical Benchmark Audit: Raw vs. Calibrated & Pooled vs. Macro Metrics

From `experiments/csca_qe_v22/v22_comparison.csv` and `experiments/csca_qe_v22/v22_uncertainty_analysis.csv`:

| System | Backbone | Epochs | Pooled $r$ | Macro $r$ | Cross-Lingual $r$ | MAE (Raw) | MAE (Cal) | Unc-Error Spearman | 90% Interval Coverage | AURC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **COMETKiwi (`wmt22-cometkiwi-da`)** | InfoXLM-Large (560M) | — | 0.6698 | 0.6142 | 0.9128 | — | — | — | — | — |
| **CSCA-QE v1 (`E1` Regression)** | MiniLM-L12 | 5 | 0.1894 | 0.2463 | -0.0191 | 19.96 | — | 0.0000 | — | — |
| **CSCA-QE v1 (`E5` Full)** | MiniLM-L12 | 5 | 0.3176 | 0.2947 | 0.3268 | 19.48 | — | 0.1937 | — | — |
| **CSCA-QE v2 (`E6` Strong)** | XLM-R-Base (278M) | 5 | 0.3370 | 0.3789 | 0.1755 | 19.06 | — | 0.1789 | — | — |
| **CSCA-QE v2.1 (`V21-D` Full)** | MiniLM-L12 | 3 | 0.1804 | 0.3031 | -0.2112 | 19.75 | — | 0.0177 | — | — |
| **CSCA-QE v2.2 (`v22_exp1` s42)** | MiniLM-L12 | 2 | 0.2708 | 0.2240 | 0.2964 | 18.48 | 17.42 | 0.0000 | 0.000 | 17.00 |
| **CSCA-QE v2.2 (`v22_exp1` s43)** | MiniLM-L12 | 2 | 0.3029 | 0.2857 | 0.2820 | 19.19 | 17.29 | 0.0000 | 0.000 | 17.51 |
| **CSCA-QE v2.2 (`v22_exp1` s44)** | MiniLM-L12 | 2 | 0.3132 | 0.3200 | 0.2105 | 18.57 | 17.04 | 0.0000 | 0.000 | 17.03 |
| **CSCA-QE v2.2 (`v22_exp2` Full)** | MiniLM-L12 | 2 | 0.1971 | 0.2751 | -0.1350 | 19.29 | 17.72 | **-0.0494** | **0.668** | 18.37 |

---

## 3. Critical Discrepancies & Why Historical Comparisons Were Misleading

1. **Pooled $r$ vs. Within-LP Macro $r$ Divergence:**
   - `V21-D` has `Macro r = 0.3031` but `Pooled r = 0.1804` (`Cross_Lingual_r = -0.2112`), whereas `v22_exp1_s42` has `Macro r = 0.2240` but `Pooled r = 0.2708` (`Cross_Lingual_r = +0.2964`).
   - As proved in `research_architecture/cf_qe_validation/`, **pooled $r$ is heavily confounded by between-language-pair DA mean shifts** (`en-X` mean `70.09` vs `X-en` mean `47.20`, a 22.89-point gap).
2. **Uncertainty Collapse in `v22_exp2` & Calibration Failure:**
   - `v22_exp2_full_csca_s42` exhibits **negative uncertainty-error correlation** (`Unc_Error_Spearman = -0.0494`), **severe under-coverage** (`90%` nominal interval achieves only `66.8%` empirical coverage), and **worse AURC (`18.37`) than constant/zero uncertainty (`17.00`)**!
3. **Raw vs. Calibrated MAE:**
   - Global affine calibration reduces `MAE` by ~`1.0–2.1` points (`18.48 -> 17.42`), but **global calibration cannot fix group-conditional miscalibration** (e.g., `ne-en` has raw `MAE = 39.55` in `MiniLM_v22_s42` and `44.26` in `E6`).
