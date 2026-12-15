"""
Visualization suite for CSCA-QE v2.
Generates research-ready publication figures:
1. Ablation comparison (Pearson r, Spearman rho, BAD-F1)
2. Token threshold calibration sensitivity curves
3. Per-language performance breakdown radar/bar chart
4. Uncertainty risk-coverage curve
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

def generate_v2_figures(results_dir: str = "experiments/csca_qe_v2/results", output_dir: str = "experiments/csca_qe_v2/figures"):
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "v2_experimental_summary.csv")
    if not os.path.exists(summary_path):
        print(f"Summary table not found at {summary_path}. Skipping figure generation.")
        return

    df = pd.read_csv(summary_path)

    # 1. Ablation Comparison Bar Chart
    fig, ax1 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.28

    color1 = "#1f77b4" # Blue for Pearson
    color2 = "#2ca02c" # Green for Spearman
    color3 = "#d62728" # Red for BAD-F1

    rects1 = ax1.bar(x - width, df["Pearson_r"], width, label="Pearson r", color=color1, alpha=0.85)
    rects2 = ax1.bar(x, df["Spearman_rho"], width, label="Spearman rho", color=color2, alpha=0.85)

    ax2 = ax1.twinx()
    rects3 = ax2.bar(x + width, df["BAD_F1_calibrated"], width, label="BAD-F1 (Calibrated)", color=color3, alpha=0.85)

    ax1.set_ylabel("Sentence Correlation (r, rho)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Token Error Detection (BAD-F1)", fontsize=11, fontweight="bold", color=color3)
    ax2.tick_params(axis="y", labelcolor=color3)

    ax1.set_xticks(x)
    labels = [exp.replace("_", "\n") for exp in df["Experiment"]]
    ax1.set_xticklabels(labels, fontsize=9, rotation=0)
    ax1.set_title("CSCA-QE v2 Architecture Evolution & Ablation Suite", fontsize=13, fontweight="bold", pad=12)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    plt.tight_layout()
    p1 = os.path.join(output_dir, "figure_v2_ablation_comparison.png")
    plt.savefig(p1, dpi=300)
    plt.close()
    print(f"Saved {p1}")

    # 2. Risk-Coverage Uncertainty Curve (if E10 preds exist)
    e10_preds_path = os.path.join(results_dir, "e10_uncertainty_task_fusion_preds.csv")
    if os.path.exists(e10_preds_path):
        preds_df = pd.read_csv(e10_preds_path)
        valid = ~(preds_df["da_true"].isna() | preds_df["da_pred"].isna() | preds_df["da_unc"].isna())
        p_df = preds_df[valid].sort_values("da_unc").reset_index(drop=True)

        coverages = np.linspace(0.1, 1.0, 50)
        maes = []
        n_total = len(p_df)
        for cov in coverages:
            n_keep = max(1, int(n_total * cov))
            subset = p_df.iloc[:n_keep]
            mae = np.mean(np.abs(subset["da_true"] - subset["da_pred"]))
            maes.append(mae)

        plt.figure(figsize=(7, 4.5))
        plt.plot(coverages * 100, maes, marker="o", color="#2b5c8f", linewidth=2.2, label="CSCA-QE v2 (E10)")
        plt.xlabel("Coverage (% of Most Confident Predictions Kept)", fontsize=11, fontweight="bold")
        plt.ylabel("Mean Absolute Error (MAE)", fontsize=11, fontweight="bold")
        plt.title("CSCA-QE v2 Uncertainty Risk-Coverage Curve", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        p2 = os.path.join(output_dir, "figure_v2_risk_coverage.png")
        plt.savefig(p2, dpi=300)
        plt.close()
        print(f"Saved {p2}")

if __name__ == "__main__":
    generate_v2_figures()
