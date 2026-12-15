import os, json
import pandas as pd
import numpy as np
from scipy import stats

files = {
    "E5_v1": "results/predictions/e5_uncertainty_preds.csv",
    "E6_v2": "experiments/csca_qe_v2/results/e6_strong_backbone_preds.csv",
    "COMETKiwi": "experiments/csca_qe_v2/results/cometkiwi_matched_preds.csv",
    "V21_A2": "experiments/csca_qe_v21/results/v21_a2_focal_loss_s42_preds.csv",
    "V21_D": "experiments/csca_qe_v21/results/v21_d_full_csca_v21_s42_preds.csv",
}

for name, path in files.items():
    if not os.path.exists(path):
        print(f"MISSING: {path}")
        continue
    df = pd.read_csv(path)
    print(f"\n================ {name} ({len(df)} rows) ================")
    print("Columns:", list(df.columns))
    yt_col = "da_mean" if "da_mean" in df.columns else "da_true"
    for cand in ["da_pred", "pred_da", "cometkiwi_pred", "score"]:
        if cand in df.columns:
            yp_col = cand
            break
    else:
        yp_col = df.columns[-1]

    v = df.dropna(subset=[yt_col, yp_col]).copy()
    yt = v[yt_col].values
    yp = v[yp_col].values
    r_pool, _ = stats.pearsonr(yt, yp)
    rho_pool, _ = stats.spearmanr(yt, yp)
    print(f"Valid N={len(v)} | Pooled r={r_pool:.4f}, rho={rho_pool:.4f} | yt_mean={yt.mean():.2f}, yp_mean={yp.mean():.2f}, yp_std={yp.std():.2f}")

    unc_col = "da_unc" if "da_unc" in df.columns else ("pred_unc" if "pred_unc" in df.columns else None)
    if unc_col:
        u = v[unc_col].values
        err = np.abs(yt - yp)
        ur = stats.spearmanr(u, err)[0] if np.std(u) > 1e-9 else 0.0
        print(f"Uncertainty ({unc_col}): mean={u.mean():.4f}, std={u.std():.4f}, min={u.min():.4f}, max={u.max():.4f}, Spearman(|err|)={ur:.4f}")

    rows = []
    for lp, g in v.groupby("language_pair"):
        r_lp = stats.pearsonr(g[yt_col], g[yp_col])[0] if g[yt_col].std() > 1e-9 and g[yp_col].std() > 1e-9 else 0.0
        rho_lp = stats.spearmanr(g[yt_col], g[yp_col])[0] if g[yt_col].std() > 1e-9 and g[yp_col].std() > 1e-9 else 0.0
        rows.append((lp, len(g), g[yt_col].mean(), g[yp_col].mean(), g[yp_col].std(), r_lp, rho_lp, np.mean(np.abs(g[yt_col] - g[yp_col]))))
    lp_df = pd.DataFrame(rows, columns=["LP", "N", "yt_mean", "yp_mean", "yp_std", "r", "rho", "MAE"])
    print(lp_df.round(4).to_string(index=False))
    print(f"Macro-Pearson: {lp_df['r'].mean():.4f} | Macro-Spearman: {lp_df['rho'].mean():.4f}")
    lp_means = lp_df[["yt_mean", "yp_mean"]]
    print(f"Cross-lingual r: {stats.pearsonr(lp_means['yt_mean'], lp_means['yp_mean'])[0]:.4f}")
