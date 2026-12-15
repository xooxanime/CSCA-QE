"""
Publication Figure Generation Suite for CSCA-QE v2.1.

Generates:
1. v21_ablation_comparison.png: Architecture evolution & ablation comparison (Pearson r, Spearman rho, BAD-F1)
2. v21_training_curves.png: Epoch loss and validation Pearson r convergence curves
3. v21_language_performance.png: Multilingual radar/bar chart of per-language-pair performance
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

def generate_v21_figures(
    results_dir: str = "experiments/csca_qe_v21/results",
    output_dir: str = "experiments/csca_qe_v21/figures"
):
    os.makedirs(output_dir, exist_ok=True)
    registry_path = "experiments/csca_qe_v21/experiment_registry.csv"

    # 1. Ablation Comparison Bar Chart
    if os.path.exists(registry_path):
        df_reg = pd.read_csv(registry_path)
        fig, ax1 = plt.subplots(figsize=(11, 5.5))
        x = np.arange(len(df_reg))
        width = 0.26

        color1 = "#1f77b4"  # Blue for Pearson
        color2 = "#2ca02c"  # Green for Spearman
        color3 = "#d62728"  # Red for BAD-F1

        rects1 = ax1.bar(x - width, df_reg["test_pearson_r"], width, label="Pearson r", color=color1, alpha=0.85)
        rects2 = ax1.bar(x, df_reg["test_spearman_rho"], width, label="Spearman rho", color=color2, alpha=0.85)

        ax2 = ax1.twinx()
        rects3 = ax2.bar(x + width, df_reg["bad_f1_calibrated"], width, label="BAD-F1 (Calibrated)", color=color3, alpha=0.85)

        ax1.set_ylabel("Sentence Correlation (r, rho)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Token Error Detection (BAD-F1)", fontsize=11, fontweight="bold", color=color3)
        ax2.tick_params(axis="y", labelcolor=color3)

        ax1.set_xticks(x)
        labels = [exp.replace("_", "\n") for exp in df_reg["experiment_id"]]
        ax1.set_xticklabels(labels, fontsize=8.5, rotation=0)
        ax1.set_title("CSCA-QE v2.1 Architecture Evolution & Component Ablations", fontsize=13, fontweight="bold", pad=12)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

        plt.tight_layout()
        p1 = os.path.join(output_dir, "v21_ablation_comparison.png")
        plt.savefig(p1, dpi=300)
        plt.close()
        print(f"Saved {p1}")

    # 2. Training Curves
    selected_metrics_path = os.path.join(results_dir, "v21_d_full_csca_v21_s42_metrics.json")
    if os.path.exists(selected_metrics_path):
        with open(selected_metrics_path) as f:
            data = json.load(f)
        hist = data.get("train_history", [])
        if hist:
            epochs = [h["epoch"] for h in hist]
            losses = [h["avg_loss"] for h in hist]
            val_rs = [h["val_pearson_r"] for h in hist]
            val_f1s = [h["val_bad_f1"] for h in hist]

            fig, ax1 = plt.subplots(figsize=(7, 4.5))
            color_loss = "#e41a1c"
            color_r = "#377eb8"
            color_f1 = "#4daf4a"

            ax1.plot(epochs, losses, marker="o", color=color_loss, label="Training Loss", linewidth=2.0)
            ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
            ax1.set_ylabel("Training Loss", color=color_loss, fontsize=11, fontweight="bold")
            ax1.tick_params(axis="y", labelcolor=color_loss)
            ax1.set_xticks(epochs)

            ax2 = ax1.twinx()
            ax2.plot(epochs, val_rs, marker="s", color=color_r, label="Val Pearson r", linewidth=2.0, linestyle="--")
            ax2.plot(epochs, val_f1s, marker="^", color=color_f1, label="Val BAD-F1", linewidth=2.0, linestyle=":")
            ax2.set_ylabel("Validation Metrics", color=color_r, fontsize=11, fontweight="bold")
            ax2.tick_params(axis="y", labelcolor=color_r)

            plt.title("CSCA-QE v2.1 Convergence & Validation Progression", fontsize=12, fontweight="bold", pad=10)
            plt.tight_layout()
            p2 = os.path.join(output_dir, "v21_training_curves.png")
            plt.savefig(p2, dpi=300)
            plt.close()
            print(f"Saved {p2}")

    # 3. Per-Language Pair Performance Bar Chart
    if os.path.exists(selected_metrics_path):
        with open(selected_metrics_path) as f:
            data = json.load(f)
        per_lp = data.get("per_language", {})
        if per_lp:
            lps = sorted(per_lp.keys())
            pearsons = [per_lp[lp]["pearson_r"] for lp in lps]
            spearmans = [per_lp[lp]["spearman_rho"] for lp in lps]

            fig, ax = plt.subplots(figsize=(9, 4.8))
            x = np.arange(len(lps))
            width = 0.35

            ax.bar(x - width/2, pearsons, width, label="Pearson r", color="#2b5c8f", alpha=0.85)
            ax.bar(x + width/2, spearmans, width, label="Spearman rho", color="#469990", alpha=0.85)

            ax.set_ylabel("Correlation", fontsize=11, fontweight="bold")
            ax.set_xlabel("Language Pair", fontsize=11, fontweight="bold")
            ax.set_title("CSCA-QE v2.1 Multilingual Quality Estimation Performance by Language Pair", fontsize=12, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(lps, fontsize=9.5)
            ax.legend(frameon=True)
            ax.grid(True, linestyle="--", alpha=0.6)

            plt.tight_layout()
            p3 = os.path.join(output_dir, "v21_language_performance.png")
            plt.savefig(p3, dpi=300)
            plt.close()
            print(f"Saved {p3}")

if __name__ == "__main__":
    generate_v21_figures()
