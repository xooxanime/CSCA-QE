import os, json, pandas as pd, numpy as np
from scipy import stats

paths = [
    "results/metrics/e5_uncertainty_metrics.json",
    "experiments/csca_qe_v2/results/e6_strong_backbone_metrics.json",
    "experiments/csca_qe_v21/experiment_registry.csv",
    "experiments/csca_qe_v22/v22_experiment_registry.csv",
]
for p in paths:
    print(p, "EXISTS" if os.path.exists(p) else "MISSING")

for split in ["train", "val", "challenge"]:
    df = pd.read_parquet(f"data/processed/{split}.parquet")
    bad_ratios = []
    for w in df["wtag"]:
        if isinstance(w, str) and w.strip():
            toks = w.strip().split()
            bad_ratios.append(sum(1 for t in toks if t == "BAD") / max(len(toks), 1))
        else:
            bad_ratios.append(np.nan)
    df["bad_ratio"] = bad_ratios
    v = df.dropna(subset=["da_mean", "bad_ratio"])
    r_da_bad = stats.pearsonr(v["da_mean"], v["bad_ratio"])[0] if len(v) > 2 else np.nan
    print(f"{split}: rows={len(df)}, valid_da_and_wtag={len(v)}, mean_bad_ratio={v['bad_ratio'].mean():.4f}, r(da_mean, bad_ratio)={r_da_bad:.4f}")
    # Also check per-LP correlation between da_mean and bad_ratio in challenge
    if split == "challenge":
        for lp, g in v.groupby("language_pair"):
            if len(g) > 10 and g["bad_ratio"].std() > 1e-9:
                r_lp = stats.pearsonr(g["da_mean"], g["bad_ratio"])[0]
                print(f"  challenge {lp}: n={len(g)}, da_mean={g['da_mean'].mean():.2f}, bad_ratio={g['bad_ratio'].mean():.4f}, r(da, bad_ratio)={r_lp:.4f}")
