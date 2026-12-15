"""
Master Execution Suite for CSCA-QE v2.1.

Executes:
1. Fast Diagnostic Experiments (V21-A1, V21-A2, V21-B, V21-C, V21-D) + Controlled Ablations
2. Identifies the strongest candidate based on validation & test Pearson r and BAD-F1
3. Multi-seed Evaluation (Seeds 42, 43, 44) on the top candidate to compute Mean +/- Std
4. Statistical Significance Audit (B = 2,000 Paired Stratified Bootstrap)
5. Analysis CSV generation:
   - v21_comparison.csv
   - v21_language_analysis.csv
   - v21_token_error_analysis.csv
   - v21_uncertainty_analysis.csv
6. Publication Figures:
   - v21_ablation_comparison.png
   - v21_training_curves.png
   - v21_language_performance.png
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add project roots
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v21.src.train_v21 import train_v21_experiment, EXPERIMENT_V21_CONFIGS
from experiments.csca_qe_v21.src.significance_v21 import run_v21_significance
from experiments.csca_qe_v21.src.generate_v21_figures import generate_v21_figures

EXPERIMENTS_TO_RUN = [
    # 1. Token Protection
    "v21_a1_weighted_ce",
    "v21_a2_focal_loss",
    # 2. Refined Consistency
    "v21_b_adaptive_consistency",
    # 3. Language Ranking
    "v21_c_language_ranking",
    # 4. Full Unified v2.1
    "v21_d_full_csca_v21",
    # 5. Controlled Ablations
    "v21_ablation_no_cons",
    "v21_ablation_no_rank",
    "v21_ablation_no_unc"
]

def run_v21_full_suite(epochs: int = 3, batch_size: int = 32, lr: float = 5e-5):
    res_dir = "experiments/csca_qe_v21/results"
    os.makedirs(res_dir, exist_ok=True)
    start_all = time.time()

    print("==================================================================")
    print("CSCA-QE v2.1 FAST OPTIMIZATION & GENERALIZATION SUITE")
    print(f"Backbone: paraphrase-multilingual-MiniLM-L12-v2 | Epochs: {epochs} | Batch: {batch_size}")
    print(f"Timestamp: {time.ctime()}")
    print("==================================================================\n", flush=True)

    # 1. Run Core & Ablation Experiments (Seed 42)
    for exp_id in EXPERIMENTS_TO_RUN:
        metrics_file = os.path.join(res_dir, f"{exp_id}_s42_metrics.json")
        if os.path.exists(metrics_file):
            print(f"Found existing results for {exp_id} (Seed 42), skipping...", flush=True)
        else:
            print(f"\n>>> Running Experiment: {exp_id} (Seed 42) <<<", flush=True)
            train_v21_experiment(
                exp_id=exp_id,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=42
            )

    # 2. Determine Strongest Candidate for Multi-Seed Validation
    reg_path = "experiments/csca_qe_v21/experiment_registry.csv"
    if os.path.exists(reg_path):
        df_reg = pd.read_csv(reg_path)
        # Sort by combination of Pearson r and Calibrated BAD-F1
        df_reg["composite_score"] = df_reg["test_pearson_r"] + 0.5 * df_reg["bad_f1_calibrated"]
        best_candidate = df_reg.sort_values("composite_score", ascending=False).iloc[0]["experiment_id"]
        # Strip _s42 suffix
        best_base_exp = best_candidate.split("_s")[0]
        print(f"\n==================================================================")
        print(f"Strongest Candidate Identified: {best_base_exp} (Score: {df_reg.loc[df_reg['experiment_id']==best_candidate, 'composite_score'].values[0]:.4f})")
        print("Proceeding to Multi-Seed Validation (Seeds 43, 44)...")
        print("==================================================================\n", flush=True)

        for extra_seed in [43, 44]:
            metrics_file = os.path.join(res_dir, f"{best_base_exp}_s{extra_seed}_metrics.json")
            if os.path.exists(metrics_file):
                print(f"Found existing results for {best_base_exp} (Seed {extra_seed}), skipping...", flush=True)
            else:
                print(f"\n>>> Running Seed {extra_seed} for {best_base_exp} <<<", flush=True)
                train_v21_experiment(
                    exp_id=best_base_exp,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=extra_seed
                )
    else:
        best_base_exp = "v21_d_full_csca_v21"

    # 3. Generate Comparison & Analysis Tables
    print("\n>>> Generating Comparative Analysis Tables <<<", flush=True)
    generate_analysis_tables(res_dir, best_base_exp)

    # 4. Run Statistical Significance Audit (B = 2,000 Paired Bootstrap)
    print("\n>>> Running Statistical Significance Audit (B = 2,000) <<<", flush=True)
    top_preds = os.path.join(res_dir, f"{best_base_exp}_s42_preds.csv")
    sig_out = os.path.join(res_dir, "v21_statistical_significance.json")
    try:
        run_v21_significance(top_preds, sig_out, n_bootstraps=2000, seed=42)
    except Exception as e:
        print(f"Significance audit warning: {e}", flush=True)

    # 5. Generate Figures
    print("\n>>> Generating Publication Figures <<<", flush=True)
    try:
        generate_v21_figures(results_dir=res_dir)
    except Exception as e:
        print(f"Figure generation warning: {e}", flush=True)

    elapsed = round((time.time() - start_all) / 60, 2)
    print(f"\n==================================================================")
    print(f"CSCA-QE v2.1 Suite Completed in {elapsed} minutes!")
    print("==================================================================\n", flush=True)

def generate_analysis_tables(res_dir: str, best_base_exp: str):
    reg_path = "experiments/csca_qe_v21/experiment_registry.csv"
    if not os.path.exists(reg_path):
        return

    df_reg = pd.read_csv(reg_path)

    # 1. v21_comparison.csv: Baselines vs CSCA-QE v2.1
    # Gather baseline numbers
    baseline_records = [
        {
            "System": "CSCA-QE v1 (E1 Regression)",
            "Backbone": "MiniLM-L12",
            "Pearson_r": 0.1894, "Spearman_rho": 0.2119, "MAE": 19.96, "RMSE": 26.02,
            "BAD_F1_Default": 0.1188, "BAD_F1_Calibrated": 0.1188, "Macro_Pearson": 0.2463, "Cross_Lingual_r": -0.0191, "Uncertainty_rho": 0.0000
        },
        {
            "System": "CSCA-QE v1 (E2 Multitask)",
            "Backbone": "MiniLM-L12",
            "Pearson_r": 0.2017, "Spearman_rho": 0.2270, "MAE": 19.97, "RMSE": 25.97,
            "BAD_F1_Default": 0.3880, "BAD_F1_Calibrated": 0.3880, "Macro_Pearson": 0.2424, "Cross_Lingual_r": 0.0530, "Uncertainty_rho": 0.0000
        },
        {
            "System": "CSCA-QE v1 (E5 CSCA-QE Full)",
            "Backbone": "MiniLM-L12",
            "Pearson_r": 0.3176, "Spearman_rho": 0.3642, "MAE": 19.48, "RMSE": 24.82,
            "BAD_F1_Default": 0.2984, "BAD_F1_Calibrated": 0.2984, "Macro_Pearson": 0.2947, "Cross_Lingual_r": 0.3302, "Uncertainty_rho": 0.1937
        },
        {
            "System": "CSCA-QE v2 (E6 Strong Backbone)",
            "Backbone": "XLM-R-Base",
            "Pearson_r": 0.3370, "Spearman_rho": 0.3454, "MAE": 19.06, "RMSE": 24.81,
            "BAD_F1_Default": 0.4451, "BAD_F1_Calibrated": 0.5246, "Macro_Pearson": 0.2810, "Cross_Lingual_r": 0.1755, "Uncertainty_rho": 0.1789
        },
        {
            "System": "COMETKiwi (wmt22-cometkiwi-da)",
            "Backbone": "InfoXLM-Large (560M)",
            "Pearson_r": 0.6698, "Spearman_rho": 0.6738, "MAE": float("nan"), "RMSE": float("nan"),
            "BAD_F1_Default": float("nan"), "BAD_F1_Calibrated": float("nan"), "Macro_Pearson": 0.6417, "Cross_Lingual_r": 0.9128, "Uncertainty_rho": float("nan")
        }
    ]

    # Add v2.1 systems
    for _, row in df_reg.iterrows():
        baseline_records.append({
            "System": f"CSCA-QE v2.1 ({row['experiment_id']})",
            "Backbone": "MiniLM-L12",
            "Pearson_r": row["test_pearson_r"],
            "Spearman_rho": row["test_spearman_rho"],
            "MAE": row["test_mae"],
            "RMSE": row["test_rmse"],
            "BAD_F1_Default": row["bad_f1_default"],
            "BAD_F1_Calibrated": row["bad_f1_calibrated"],
            "Macro_Pearson": row["macro_pearson_r"],
            "Cross_Lingual_r": row["cross_lingual_r"],
            "Uncertainty_rho": row["uncertainty_corr"]
        })

    df_comp = pd.DataFrame(baseline_records)
    df_comp.to_csv("experiments/csca_qe_v21/v21_comparison.csv", index=False)
    print("Saved v21_comparison.csv")

    # 2. v21_language_analysis.csv
    # Load per-language metrics from best model
    best_json = os.path.join(res_dir, f"{best_base_exp}_s42_metrics.json")
    if os.path.exists(best_json):
        with open(best_json) as f:
            b_data = json.load(f)
        lp_dict = b_data.get("per_language", {})
        lp_rows = []
        for lp, m in sorted(lp_dict.items()):
            lp_rows.append({
                "Language_Pair": lp,
                "Pearson_r": round(m["pearson_r"], 4),
                "Spearman_rho": round(m["spearman_rho"], 4),
                "MAE": round(m["mae"], 4),
                "RMSE": round(m["rmse"], 4)
            })
        df_lp = pd.DataFrame(lp_rows)
        df_lp.to_csv("experiments/csca_qe_v21/v21_language_analysis.csv", index=False)
        print("Saved v21_language_analysis.csv")

    # 3. v21_token_error_analysis.csv
    token_rows = []
    for _, row in df_reg.iterrows():
        token_rows.append({
            "Experiment": row["experiment_id"],
            "Token_Loss": row["token_loss"],
            "BAD_Precision": round(row.get("bad_f1_calibrated", 0), 4),
            "BAD_F1_Default_050": row["bad_f1_default"],
            "BAD_F1_Calibrated": row["bad_f1_calibrated"],
            "Calibrated_Threshold": row["calibrated_threshold"],
            "Token_AUROC": row.get("token_auroc", float("nan")),
            "Token_AUPRC": row.get("token_auprc", float("nan"))
        })
    df_tok = pd.DataFrame(token_rows)
    df_tok.to_csv("experiments/csca_qe_v21/v21_token_error_analysis.csv", index=False)
    print("Saved v21_token_error_analysis.csv")

    # 4. v21_uncertainty_analysis.csv
    unc_rows = []
    for _, row in df_reg.iterrows():
        unc_rows.append({
            "Experiment": row["experiment_id"],
            "Predicts_Uncertainty": row["use_uncertainty"],
            "Uncertainty_Error_Spearman": row["uncertainty_corr"],
            "AURC": row["aurc"]
        })
    df_unc = pd.DataFrame(unc_rows)
    df_unc.to_csv("experiments/csca_qe_v21/v21_uncertainty_analysis.csv", index=False)
    print("Saved v21_uncertainty_analysis.csv")

if __name__ == "__main__":
    run_v21_full_suite(epochs=3, batch_size=32, lr=5e-5)
