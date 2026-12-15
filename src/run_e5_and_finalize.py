"""
Script to run E5 (Full CSCA-QE), update metrics, run bootstrap tests, and generate all visualizations.
"""
import os
import sys
import json
import time
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import pandas as pd
from src.train import train_experiment
from src.metrics import compute_uncertainty_metrics, paired_bootstrap_test
from src.visualize_results import compile_all_results

def update_existing_uncertainty_metrics():
    """Recalculate uncertainty metrics on E1-E4 predictions with NaN filtering."""
    preds_dir = os.path.join("results", "predictions")
    metrics_dir = os.path.join("results", "metrics")
    summary_path = os.path.join("results", "experiment_summary.json")

    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    exp_map = {
        "e1_regression": "E1 — Regression Baseline",
        "e2_multitask": "E2 — Multitask (Reg + Token)",
        "e3_consistency": "E3 — +Consistency Loss",
        "e4_ranking": "E4 — +Ranking Loss"
    }

    for exp_id, summary_label in exp_map.items():
        pred_file = os.path.join(preds_dir, f"{exp_id}_preds.csv")
        metric_file = os.path.join(metrics_dir, f"{exp_id}_metrics.json")
        if os.path.exists(pred_file) and os.path.exists(metric_file):
            df = pd.read_csv(pred_file)
            unc = compute_uncertainty_metrics(df["da_true"].values, df["da_pred"].values, df["da_unc"].values)
            with open(metric_file, "r", encoding="utf-8") as f:
                m_data = json.load(f)
            m_data["uncertainty"] = unc
            with open(metric_file, "w", encoding="utf-8") as f:
                json.dump(m_data, f, indent=2)

            if summary_label in summary and "metrics" in summary[summary_label]:
                summary[summary_label]["metrics"]["uncertainty"] = unc

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[OK] Updated uncertainty metrics for E1-E4.")

def main():
    print("Step 1: Updating existing metrics...")
    update_existing_uncertainty_metrics()

    print("\nStep 2: Training E5 (Full CSCA-QE with Uncertainty)...")
    exp_label = "E5 — Full CSCA-QE (+Uncertainty)"
    cfg_path = "configs/full_model.yaml"
    start_t = time.time()
    
    e5_metrics = train_experiment(cfg_path)
    elapsed = time.time() - start_t
    print(f"\n[OK] {exp_label} completed in {elapsed/60:.2f} min")

    # Update summary json
    summary_path = os.path.join("results", "experiment_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    summary[exp_label] = {
        "config": cfg_path,
        "elapsed_min": round(elapsed / 60, 2),
        "metrics": e5_metrics,
        "status": "OK"
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved {exp_label} to {summary_path}")

    # Step 3: Run Paired Bootstrap Significance Tests
    print("\nStep 3: Computing Paired Bootstrap Statistical Significance...")
    preds_dir = os.path.join("results", "predictions")
    e1_preds = pd.read_csv(os.path.join(preds_dir, "e1_regression_preds.csv"))
    e5_preds = pd.read_csv(os.path.join(preds_dir, "e5_uncertainty_preds.csv"))

    # Align predictions on UID
    merged = pd.merge(e1_preds, e5_preds, on="uid", suffixes=("_e1", "_e5"))
    y_true = merged["da_true_e1"].values
    y_e1 = merged["da_pred_e1"].values
    y_e5 = merged["da_pred_e5"].values

    boot_results = paired_bootstrap_test(y_true, y_e1, y_e5, n_bootstraps=1000, seed=42)
    print(f"Paired Bootstrap Test (E5 vs E1):")
    print(f"  Delta Pearson r: {boot_results['observed_diff_r']:.4f} (p-value: {boot_results['p_value_r']:.4e})")
    print(f"  95% CI: [{boot_results['ci_95_r'][0]:.4f}, {boot_results['ci_95_r'][1]:.4f}]")
    print(f"  Delta Spearman rho: {boot_results['observed_diff_rho']:.4f} (p-value: {boot_results['p_value_rho']:.4e})")
    print(f"  95% CI: [{boot_results['ci_95_rho'][0]:.4f}, {boot_results['ci_95_rho'][1]:.4f}]")

    bootstrap_file = os.path.join("results", "bootstrap_significance_e5_vs_e1.json")
    with open(bootstrap_file, "w", encoding="utf-8") as f:
        json.dump(boot_results, f, indent=2)
    print(f"[OK] Saved {bootstrap_file}")

    # Step 4: Generate All Publication Figures and Tables
    print("\nStep 4: Compiling all tables and generating figures...")
    compile_all_results()
    print("\n=== PIPELINE FULLY COMPLETED ===")

if __name__ == "__main__":
    main()
