import json, pandas as pd, numpy as np
from scipy import stats

with open("experiments/csca_qe_v2/results/cometkiwi_matched_eval.json") as f:
    ck = json.load(f)
print("COMETKiwi per_language_pearson:", ck["per_language_pearson"])

df_v22_lp = pd.read_csv("experiments/csca_qe_v22/v22_language_analysis.csv")
print("\nv22_exp1_s42 (v22_language_analysis.csv):")
print(df_v22_lp[["Language_Pair", "Seen_in_Train", "N_Valid", "Pearson_r", "MAE"]].to_string(index=False))

# Compute exact per-LP Pearson r on identical 2,443 valid DA for E5, E6, v22_exp1_s42, v22_exp2_s42
for name, path in [
    ("E5", "results/predictions/e5_uncertainty_preds.csv"),
    ("E6", "experiments/csca_qe_v2/results/e6_strong_backbone_preds.csv"),
    ("v22_exp1_s42", "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv"),
    ("v22_exp2_s42", "experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_preds.csv"),
]:
    df = pd.read_csv(path).dropna(subset=["da_true", "da_pred"])
    lps = {}
    for lp, g in df.groupby("language_pair"):
        lps[lp] = round(float(stats.pearsonr(g["da_true"], g["da_pred"])[0]), 4)
    print(f"\n{name} (N={len(df)}):", lps)
