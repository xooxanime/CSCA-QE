"""
Finalize Analysis:
- Update summary records
- Run pairwise bootstrap tests
- Generate all publication tables and figures
"""
import os
import sys
import json
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import pandas as pd
from src.metrics import paired_bootstrap_test
from src.visualize_results import compile_all_results

def main():
    print("Step 1: Updating experiment_summary.json with E5...")
    summary_path = os.path.join("results", "experiment_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    e5_metric_file = os.path.join("results", "metrics", "e5_uncertainty_metrics.json")
    with open(e5_metric_file, "r", encoding="utf-8") as f:
        e5_metrics = json.load(f)

    summary["E5 — Full CSCA-QE (+Uncertainty)"] = {
        "config": "configs/full_model.yaml",
        "elapsed_min": 23.31,
        "metrics": e5_metrics,
        "status": "OK"
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("  [OK] Saved E5 to experiment_summary.json")

    print("\nStep 2: Computing Paired Bootstrap Statistical Tests...")
    preds_dir = os.path.join("results", "predictions")
    e5_df = pd.read_csv(os.path.join(preds_dir, "e5_uncertainty_preds.csv"))

    bootstrap_results = {}
    baselines = [
        ("e1_regression", "E1 (Regression Baseline)"),
        ("e2_multitask", "E2 (Multitask Reg+Tok)"),
        ("e3_consistency", "E3 (+Consistency)"),
        ("e4_ranking", "E4 (+Ranking)")
    ]

    for b_id, b_name in baselines:
        b_file = os.path.join(preds_dir, f"{b_id}_preds.csv")
        if os.path.exists(b_file):
            b_df = pd.read_csv(b_file)
            merged = pd.merge(b_df, e5_df, on="uid", suffixes=("_base", "_e5"))
            y_t = merged["da_true_e5"].values
            y_b = merged["da_pred_base"].values
            y_e5 = merged["da_pred_e5"].values

            boot = paired_bootstrap_test(y_t, y_b, y_e5, n_bootstraps=1000, seed=42)
            print(f"\nPaired Bootstrap: E5 vs {b_name}")
            print(f"  Observed Delta Pearson r   : +{boot['observed_diff_r']:.4f} (p-value: {boot['p_value_r']:.4e})")
            print(f"  95% Bootstrap CI for Delta r: [{boot['ci_95_r'][0]:.4f}, {boot['ci_95_r'][1]:.4f}]")
            print(f"  Observed Delta Spearman rho: +{boot['observed_diff_rho']:.4f} (p-value: {boot['p_value_rho']:.4e})")
            print(f"  95% Bootstrap CI for Delta rho: [{boot['ci_95_rho'][0]:.4f}, {boot['ci_95_rho'][1]:.4f}]")

            bootstrap_results[b_id] = {
                "baseline_name": b_name,
                "comparison": f"E5 vs {b_name}",
                "results": boot
            }

    boot_out = os.path.join("results", "bootstrap_significance_all.json")
    with open(boot_out, "w", encoding="utf-8") as f:
        json.dump(bootstrap_results, f, indent=2)
    print(f"\n  [OK] Saved all bootstrap tests to {boot_out}")

    print("\nStep 3: Compiling all tables and generating publication figures...")
    compile_all_results()

    print("\n=======================================================")
    print("  ALL EXPERIMENTAL PHASES AND EVALUATIONS COMPLETED!")
    print("=======================================================")

if __name__ == "__main__":
    main()
