"""
Sequential Runner and Analysis Suite for CSCA-QE v2.

Runs E6 through E10 and key ablations in sequence, logging validation diagnostics
and generating the final ablation matrix and figures.
"""
import os
import sys
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path

# Add project roots
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v2.src.train_v2 import train_experiment, EXPERIMENT_CONFIGS

EXPERIMENTS_TO_RUN = [
    "e6_strong_backbone",
    "e7_adaptive_consistency",
    "e8_improved_ranking",
    "e9_gradient_management",
    "e10_uncertainty_task_fusion",
    # Key ablations
    "ablation_no_adaptive_consistency",
    "ablation_no_improved_ranking",
    "ablation_no_pcgrad"
]

def run_suite(backbone: str = "FacebookAI/xlm-roberta-base", epochs: int = 2, batch_size: int = 8, lr: float = 3e-5):
    res_dir = "experiments/csca_qe_v2/results"
    os.makedirs(res_dir, exist_ok=True)
    summary_records = []

    print(f"==================================================================")
    print(f"CSCA-QE v2 Experimental Suite: Running {len(EXPERIMENTS_TO_RUN)} experiments")
    print(f"Backbone: {backbone} | Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr}")
    print(f"==================================================================\n")

    for exp_id in EXPERIMENTS_TO_RUN:
        metrics_file = os.path.join(res_dir, f"{exp_id}_metrics.json")
        if os.path.exists(metrics_file):
            print(f"Found existing results for {exp_id}, loading...")
            with open(metrics_file) as f:
                res = json.load(f)
        else:
            print(f"\n>>> Running Experiment: {exp_id} <<<")
            res = train_experiment(
                exp_id=exp_id,
                backbone_name=backbone,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=42
            )

        sent = res["test_sentence_metrics"]
        tok_def = res["test_token_default_050"]
        tok_cal = res["test_token_calibrated"]

        summary_records.append({
            "Experiment": exp_id,
            "Description": res["description"],
            "Pearson_r": round(sent["pearson_r"], 4),
            "Spearman_rho": round(sent["spearman_rho"], 4),
            "MAE": round(sent["mae"], 4),
            "RMSE": round(sent["rmse"], 4),
            "BAD_F1_thr050": round(tok_def["bad_f1"], 4),
            "BAD_Prec_thr050": round(tok_def["bad_precision"], 4),
            "BAD_Rec_thr050": round(tok_def["bad_recall"], 4),
            "BAD_F1_calibrated": round(tok_cal["bad_f1"], 4),
            "Calibrated_Threshold": round(res["val_calibrated_threshold"], 2),
            "Cross_Lingual_r": round(res["test_cross_lingual_pearson_r"], 4),
            "Uncertainty_Corr": round(res["test_uncertainty_error_spearman"], 4),
            "Train_Time_s": res.get("training_time_sec", 0)
        })

    # Save summary table
    df_summary = pd.DataFrame(summary_records)
    summary_csv = os.path.join(res_dir, "v2_experimental_summary.csv")
    df_summary.to_csv(summary_csv, index=False)
    print(f"\n==================================================================")
    print(f"CSCA-QE v2 Experimental Suite Completed!")
    print(f"Saved summary to {summary_csv}")
    print(f"==================================================================\n")
    print(df_summary.to_string(index=False))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    run_suite(backbone=args.backbone, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
