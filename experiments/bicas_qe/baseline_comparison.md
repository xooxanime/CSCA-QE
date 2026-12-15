# Baseline Comparison (Phase E)

All baselines and frozen probes are evaluated on the **identical `Full2443` split ($N=2,443$: $1,867$ `en-X` + $576$ `X-en`)** using frozen checkpoints (`train.parquet`/`val.parquet` used only where post-hoc fitting is required).

## 1. Fair Compatibility & Protocol Notes
- **Reproduced Fairly on `Full2443`:** `v22_exp1_s42` (raw + `val.parquet` affine calibrated), `v22_exp2_NativeUnc`, `E5_NativeUnc`, `E6_XLMR_Base` (see `cf_qe_validation` for full `E6` DA metrics: `Pooled r=0.3327`, `MAE=19.08`), `Mahalanobis_LP_OOD` (Ledoit-Wolf precision on `train.parquet` `MiniLM_v22_s42` embeddings), `Frozen_RBF_GP` (SNGP-style RBF kernel density on `train.parquet` embeddings; **note:** frozen-backbone proxy rather than end-to-end SN-trained SNGP, since zero training is permitted in Phase E), and `Frozen_BiAlign_*` probes.
- **Not Re-run on `Full2443`:** `COMETKiwi` was evaluated on `Probe300` (`r=0.6785`, `MAE=15.40`) in `cf_qe_validation`; it has no native uncertainty head.

---

## 2. Conditional Reliability Comparison (`Full2443`)

| Method | Group | MAE | Unc-Err Spearman (95% CI) | AURC | Oracle AURC | Excess AURC |
|---|---|---:|---:|---:|---:|---:|
| `v22_exp2_NativeUnc` | Overall | 19.29 | -0.0494 [-0.090, -0.011] | 20.01 | 7.97 | 12.04 |
| `E5_NativeUnc` | Overall | 19.48 | **+0.1937** [+0.154, +0.231] | **16.35** | 8.25 | **8.10** |
| `v22_s42_Mahalanobis_OOD` | Overall | 18.48 | +0.0664 [+0.028, +0.103] | 17.22 | 7.67 | 9.55 |
| `v22_s42_Frozen_RBF_GP` | Overall | 18.48 | +0.0847 [+0.049, +0.121] | 16.94 | 7.67 | 9.28 |
| `v22_s42_Frozen_BiAlign_Omit` | Overall | 18.48 | -0.2428 [-0.281, -0.203] | 22.67 | 7.67 | 15.00 |
| `v22_s42_Frozen_BiAlign_Entropy` | Overall | 18.48 | -0.2451 [-0.284, -0.202] | 23.15 | 7.67 | 15.49 |
| **Within `Seen (en-X)` ($N=1,867$)** | | | | | | |
| `v22_exp2_NativeUnc` | Seen | 14.64 | +0.0501 [+0.006, +0.097] | 13.87 | 6.47 | 7.40 |
| `E5_NativeUnc` | Seen | 15.08 | +0.0558 [+0.010, +0.102] | 14.33 | 6.82 | 7.51 |
| `v22_s42_Mahalanobis_OOD` | Seen | 14.36 | -0.0584 [-0.102, -0.015] | 15.04 | 6.25 | 8.79 |
| `v22_s42_Frozen_RBF_GP` | Seen | 14.36 | -0.0350 [-0.078, +0.007] | 14.74 | 6.25 | 8.49 |
| `v22_s42_Frozen_BiAlign_Omit` | Seen | 14.36 | -0.0073 [-0.050, +0.037] | 14.75 | 6.25 | 8.50 |
| **`v22_s42_Frozen_BiAlign_Entropy`** | **Seen** | **14.36** | **+0.0752** [+0.031, +0.119] | **13.47** | 6.25 | **7.22** |
| **Within `Unseen (X-en)` ($N=576$)** | | | | | | |
| `v22_exp2_NativeUnc` | Unseen | 34.38 | -0.0933 [-0.172, -0.014] | 35.67 | 17.75 | 17.91 |
| `E5_NativeUnc` | Unseen | 33.73 | **+0.1509** [+0.072, +0.230] | 30.95 | 17.38 | **13.56** |
| `v22_s42_Mahalanobis_OOD` | Unseen | 31.81 | -0.1348 [-0.222, -0.049] | 33.74 | 16.46 | 17.28 |
| `v22_s42_Frozen_RBF_GP` | Unseen | 31.81 | -0.1048 [-0.191, -0.025] | 33.16 | 16.46 | 16.70 |
| `v22_s42_Frozen_BiAlign_Omit` | Unseen | 31.81 | -0.1257 [-0.208, -0.042] | 33.93 | 16.46 | 17.47 |
| **`v22_s42_Frozen_BiAlign_Entropy`** | **Unseen** | **31.81** | **+0.0685** [-0.011, +0.146] | **30.67** | 16.46 | 14.20 |

## 3. Key Takeaways
1. **`Mahalanobis_OOD` and `Frozen_RBF_GP` fail within groups:** Both have negative `Unc_Err_Spearman` inside *both* `Seen` (`-0.0584`, `-0.0350`) and `Unseen` (`-0.1348`, `-0.1048`), and both *worsen* selective `MAE` in `Unseen` (`31.81 -> 35.72` / `34.47` at 30% coverage).
2. **`Frozen_BiAlign_Omit` (`1 - max cos`) fails:** Negative overall (`-0.2428`) and unseen (`-0.1257`).
3. **`Frozen_BiAlign_Entropy` succeeds within groups but flips when pooled:** It is the **only** frozen `MiniLM_v22_s42` signal that reduces selective `MAE` monotonically inside **both** `Seen` (`14.36 -> 13.00`) and `Unseen` (`31.81 -> 29.68`), beating `Mahalanobis`, `RBF-GP`, and `v22_exp2`—yet its pooled score (`-0.2451`) fails because `X-en` has lower baseline entropy than `en-X`!
