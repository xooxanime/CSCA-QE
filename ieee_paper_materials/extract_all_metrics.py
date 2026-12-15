"""Extract all verified machine-readable metrics and dataset stats for IEEE paper."""
import json, glob, os
import pandas as pd
import numpy as np

print("=== 1. DATASET PARQUET STATS ===")
for split in ["train", "val", "test", "challenge"]:
    df = pd.read_parquet(f"data/processed/{split}.parquet")
    da_valid = df["da_mean"].dropna()
    wtag_valid = df["has_wtag"].sum() if "has_wtag" in df.columns else 0
    pe_valid = df["has_pe"].sum() if "has_pe" in df.columns else 0
    mqm_valid = df["has_mqm"].sum() if "has_mqm" in df.columns else 0
    lps = df["language_pair"].value_counts().to_dict()
    print(f"{split}: N={len(df)}, da_valid={len(da_valid)} (mean={da_valid.mean():.2f}, std={da_valid.std():.2f}), has_wtag={int(wtag_valid)}, has_pe={int(pe_valid)}, has_mqm={int(mqm_valid)}")
    print(f"  LPs: {lps}")

print("\n=== 2. V1 RESULTS (results/final_comparison.csv & ablation_results.csv) ===")
for p in ["results/final_comparison.csv", "results/ablation_results.csv"]:
    if os.path.exists(p):
        print(f"--- {p} ---")
        print(pd.read_csv(p).to_string(index=False))

print("\n=== 3. V2 RESULTS (experiments/csca_qe_v2/results/*.json) ===")
for p in sorted(glob.glob("experiments/csca_qe_v2/results/*.json")):
    with open(p) as f:
        print(f"--- {os.path.basename(p)} ---")
        print(json.dumps(json.load(f), indent=2))

print("\n=== 4. V2.1 RESULTS (experiments/csca_qe_v21/results/*.json) ===")
for p in sorted(glob.glob("experiments/csca_qe_v21/results/*_metrics.json")):
    with open(p) as f:
        d = json.load(f)
        summary = {k: v for k, v in d.items() if not isinstance(v, dict)}
        print(f"{os.path.basename(p)}: {summary}")
        if "sentence_metrics" in d:
            print("  sent:", d["sentence_metrics"])
        if "token_metrics" in d:
            print("  tok:", d["token_metrics"])
        if "uncertainty_metrics" in d:
            print("  unc:", d["uncertainty_metrics"])

print("\n=== 5. V2.2 RESULTS (experiments/csca_qe_v22/*.csv) ===")
for p in ["v22_experiment_registry.csv", "v22_comparison.csv", "v22_ablation_comparison.csv", "v22_token_analysis.csv", "v22_statistical_analysis.csv"]:
    fp = f"experiments/csca_qe_v22/{p}"
    if os.path.exists(fp):
        print(f"--- {p} ---")
        print(pd.read_csv(fp).to_string(index=False))
