# Statistical Analysis: 3-Seed Aggregation & Paired Stratified Bootstrap

## 1. 3-Seed Summary (`comparison_results.csv`, Seeds 42, 43, 44)
- **`E0_baseline` (Control)**: Pooled $r = \mathbf{0.2956 \pm 0.0221}$, Pooled $\rho = \mathbf{0.2900}$, Pooled MAE $= \mathbf{18.75 \pm 0.39}$, Macro-$r = 0.2766$, Seen-$r = \mathbf{0.3984}$, Unseen-$r = 0.0886$.
- **`E4_outlier_rem`**: Pooled $r = 0.2941 \pm 0.0235$, MAE $= 18.83 \pm 0.39$, Unseen-$r = 0.0983$.
- **`E2_var_norm`**: Pooled $r = 0.2490 \pm 0.0544$, MAE $= 19.49 \pm 0.31$, Seen-$r = 0.3018$, Unseen-$r = 0.2145$.
- **`CORAL`**: Pooled $r = 0.2435 \pm 0.0461$, MAE $= 19.57 \pm 0.34$, Seen-$r = 0.2959$, Unseen-$r = 0.2138$.
- **`E1_mean_center`**: Pooled $r = 0.2429 \pm 0.0520$, MAE $= 19.66 \pm 0.39$, Seen-$r = 0.2969$, Unseen-$r = 0.2149$.
- **`E6_full_c2`**: Pooled $r = 0.2393 \pm 0.0453$, MAE $= 19.58 \pm 0.30$, Seen-$r = 0.2912$, Unseen-$r = 0.2043$.
- **`PCA_whiten`**: Pooled $r = -0.0087 \pm 0.0101$ (catastrophic basis rotation failure).

## 2. Paired Stratified Bootstrap ($B = 2,000$, $n = 2,443$, Seed 42 vs. `E0_baseline`)
From `evaluation/bootstrap_results.json`:
- `E1_mean_center`: $\Delta r = -0.0848$, 95% CI $[-0.0979, -0.0711]$, $p = 1.000$ (**significantly worse**; $\Delta\text{MAE} = +0.966$).
- `E2_var_norm`: $\Delta r = -0.0833$, 95% CI $[-0.0967, -0.0693]$, $p = 1.000$ (**significantly worse**; $\Delta\text{MAE} = +0.973$).
- `CORAL`: $\Delta r = -0.0783$, 95% CI $[-0.0921, -0.0645]$, $p = 1.000$ (**significantly worse**).
- `E6_full_c2`: $\Delta r = -0.0840$, $p = 1.000$ (**significantly worse**).
- `E4_outlier_rem`: $\Delta r = -0.0033$, 95% CI $[-0.0055, -0.0009]$, $p = 0.999$ (slightly worse).
- `PCA_whiten`: $\Delta r = -0.2748$, 95% CI $[-0.3282, -0.2229]$, $p = 1.000$ (catastrophic).
