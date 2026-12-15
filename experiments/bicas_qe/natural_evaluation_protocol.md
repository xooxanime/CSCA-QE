# Natural, Unperturbed Evaluation Protocol & Results (Phase F)

All primary results use **natural, unperturbed translations** from `Full2443` ($N=2,443$), prioritizing `ne-en`, `si-en`, `et-en`, and all 6 Indic `en-X` pairs. Full tables are in [language_pair_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/experiments/bicas_qe/language_pair_results.csv) and [risk_coverage_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/experiments/bicas_qe/risk_coverage_results.csv).

---

## 1. Per-Language-Pair Reliability on Priority Unseen Directions (`X-en`) & Worst-Group

| LP | N | Method | MAE | RMSE | Pearson $r$ | Unc-Err Spearman | AURC | Excess AURC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`ne-en`** *(Worst-Group)* | 193 | `v22_exp2_NativeUnc` | 44.13 | 47.08 | 0.1955 | -0.1291 | 43.83 | 15.21 |
| | | `E5_NativeUnc` | 42.03 | 44.85 | **0.2899** | -0.0096 | 40.66 | **13.40** |
| | | `Mahalanobis_OOD` | **39.55** | **42.61** | 0.0923 | -0.0880 | 41.15 | 16.27 |
| | | `Frozen_RBF_GP` | 39.55 | 42.61 | 0.0923 | +0.0055 | 39.75 | 14.88 |
| | | **`Frozen_BiAlign_Entropy`** | 39.55 | 42.61 | 0.0923 | **+0.1904** | **38.37** | 13.49 |
| **`si-en`** | 187 | `v22_exp2_NativeUnc` | 32.47 | 36.77 | 0.3142 | +0.0582 | 32.04 | 14.63 |
| | | `E5_NativeUnc` | 29.47 | 33.84 | **0.3218** | +0.0858 | **27.35** | 12.07 |
| | | `Mahalanobis_OOD` | **29.37** | **33.57** | 0.1824 | -0.1725 | 31.28 | 15.74 |
| | | `Frozen_RBF_GP` | 29.37 | 33.57 | 0.1824 | -0.2724 | 32.57 | 17.03 |
| | | **`Frozen_BiAlign_Entropy`** | 29.37 | 33.57 | 0.1824 | **+0.1161** | 27.58 | **12.04** |
| **`et-en`** | 196 | `v22_exp2_NativeUnc` | 26.59 | 32.71 | **0.3376** | +0.1187 | 23.90 | 11.97 |
| | | `E5_NativeUnc` | 29.62 | 36.12 | 0.2495 | +0.1517 | 26.44 | 13.20 |
| | | `Mahalanobis_OOD` | **26.52** | **32.21** | 0.2154 | +0.0224 | 26.90 | 14.89 |
| | | `Frozen_BiAlign_Entropy` | 26.52 | 32.21 | 0.2154 | +0.0373 | 24.91 | 12.90 |
| | | **`Frozen_BiAlign_FertNorm`** | 26.52 | 32.21 | 0.2154 | **+0.2522** | **23.02** | **11.00** |

---

## 2. Seen Directions (`en-X`) Highlights & Failures
- On `en-hi` (`N=353`), `Frozen_BiAlign_Entropy` gets `Excess_AURC = 6.28` (vs `Mahalanobis 6.32`, `RBF-GP 6.50`, `v22_exp2 5.52`).
- On `en-te` (`N=196`), *every* model struggles (`v22_exp2 Unc_Err_Spearman = -0.2877`, `E5 = -0.3022`, `Mahalanobis = -0.2421`), while `Frozen_BiAlign_Entropy` is neutral (`+0.0104`, `Excess_AURC = 9.14`, best of all tested signals!).
- **Failure Case:** On Dravidian `en-ml` and `en-ta`, `Frozen_BiAlign_Entropy` flips negative (`-0.2425` and `-0.1888`), whereas `Frozen_RBF_GP` gets `+0.2215` on `en-ml`.

---

## 3. Risk-Coverage Behavior (Within-Group Selective MAE: `100% -> 70% -> 30%`)

| Method | `Seen (en-X)` MAE (1.0 / 0.7 / 0.3) | `Unseen (X-en)` MAE (1.0 / 0.7 / 0.3) | `Overall` MAE (1.0 / 0.7 / 0.3) |
|---|---|---|---|
| `v22_exp2_NativeUnc` | 14.64 / 14.04 / 14.26 | 34.38 / 35.79 / 35.79 *(worse!)* | 19.29 / 19.87 / 21.32 *(worse!)* |
| `E5_NativeUnc` | 15.08 / 14.66 / 14.07 | 33.73 / 32.87 / **29.14** | 19.48 / 17.57 / **14.81** |
| `v22_s42_Mahalanobis_OOD` | 14.36 / 14.42 / 15.46 *(worse!)* | 31.81 / 33.03 / 35.72 *(worse!)* | 18.48 / 17.41 / 17.02 |
| `v22_s42_Frozen_RBF_GP` | 14.36 / 14.38 / 15.24 *(worse!)* | 31.81 / 32.34 / 34.47 *(worse!)* | 18.48 / 17.32 / 16.50 |
| **`v22_s42_Frozen_BiAlign_Entropy`** | **14.36 / 14.16 / 13.00** | **31.81 / 31.37 / 29.68** | 18.48 / 20.02 / 27.02 *(pooled inversion)* |
