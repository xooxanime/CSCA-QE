"""
Generate all 6 required Phase 3 figures in research_v5/figures/:
1. matching_performance_by_model.png
2. interaction_margin_distributions.png
3. correlation_vs_matching_accuracy.png
4. length_controlled_performance.png
5. per_language_sensitivity.png
6. residual_predictive_information.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "research_v5" / "results"
FIG_DIR = ROOT / "research_v5" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)


def fig1_matching_by_model():
    df = pd.read_csv(RES_DIR / "matching_accuracy.csv")
    keep_models = ["MiniLM_Exp1_s42", "MiniLM_Exp1_s43", "MiniLM_Exp1_s44", "XLM-R_E7", "C4_len_only_gbr", "C11_Qs_len_lp_gbr", "Additive_len_control"]
    sub = df[df["model"].isin(keep_models)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.barplot(data=sub, x="mode", y="match_acc_tol1e4", hue="model", ax=axes[0])
    axes[0].axhline(0.50, color="crimson", linestyle="--", linewidth=1.2, label="Chance (0.50)")
    axes[0].set_title("2x2 Crossed-Pair Matching Accuracy (D > 0)")
    axes[0].set_ylabel("Matching Accuracy")
    axes[0].set_ylim(0.35, 0.85)
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].legend(fontsize=7.5)

    sns.barplot(data=sub, x="mode", y="strict_4way_acc", hue="model", ax=axes[1])
    axes[1].axhline(0.25, color="crimson", linestyle="--", linewidth=1.2, label="Random 4-way (~0.17–0.25)")
    axes[1].set_title("Strict 4-Way Discrimination Accuracy")
    axes[1].set_ylabel("Strict 4-Way Accuracy")
    axes[1].set_ylim(0.0, 0.60)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "matching_performance_by_model.png", dpi=180)
    plt.close(fig)


def fig2_interaction_margins():
    df = pd.read_csv(RES_DIR / "interaction_margins.csv")
    sub = df[df["mode"].isin(["random", "joint_len_ctrl", "domain_joint_len_ctrl"])].copy()
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    sns.barplot(data=sub, x="model", y="std_margin_D_over_sd", hue="mode", ax=ax)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Standardized Interaction Margin (mean(D) / std(D)) Across Matching Controls")
    ax.set_ylabel("Standardized Interaction Margin")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "interaction_margin_distributions.png", dpi=180)
    plt.close(fig)


def fig3_corr_vs_matching():
    res = pd.read_csv(RES_DIR / "residual_quality.csv")
    res_1200 = res[res["dataset"] == "val_1200_matched"][["model", "raw_pearson_r", "residual_pearson_r"]]
    ma = pd.read_csv(RES_DIR / "matching_accuracy.csv")
    ma_jl = ma[ma["mode"] == "joint_len_ctrl"][["model", "match_acc_tol1e4", "strict_4way_acc"]]
    m = res_1200.merge(ma_jl, on="model", how="inner")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(m["raw_pearson_r"], m["match_acc_tol1e4"], s=110, color="#3b6ea5", zorder=3)
    for _, r in m.iterrows():
        ax.annotate(r["model"], (r["raw_pearson_r"] + 0.005, r["match_acc_tol1e4"] + 0.006), fontsize=8.5)
    ax.axhline(0.50, color="crimson", linestyle="--", linewidth=1.2, label="Chance Matching (0.50)")
    ax.set_xlabel("Conventional Validation Pearson r (N=1,200)")
    ax.set_ylabel("Joint-Length-Controlled 2x2 Matching Accuracy")
    ax.set_title("Conventional Pearson r vs Length-Controlled Bilingual Matching")
    ax.set_ylim(0.42, 0.72)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_vs_matching_accuracy.png", dpi=180)
    plt.close(fig)


def fig4_length_controlled_n1_n10():
    nc = pd.read_csv(RES_DIR / "negative_control_results.csv")
    agg = nc.groupby(["negative_type", "model"])["pair_acc"].mean().reset_index()
    keep = ["MiniLM_Exp1_s42", "XLM-R_E7", "C4_len_only_gbr", "C11_Qs_len_lp_gbr"]
    sub = agg[agg["model"].isin(keep)].copy()
    fig, ax = plt.subplots(figsize=(13, 5.2))
    sns.barplot(data=sub, x="negative_type", y="pair_acc", hue="model", ax=ax)
    ax.axhline(0.50, color="crimson", linestyle="--", linewidth=1.2, label="Chance (0.50)")
    ax.set_title("Expanded Shortcut Probes (N1–N10): Pairwise Discrimination Accuracy (5-Repeat Mean)")
    ax.set_ylabel("Pairwise Accuracy P(Q_orig > Q_neg)")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(0.30, 0.90)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "length_controlled_performance.png", dpi=180)
    plt.close(fig)


def fig5_per_language_sensitivity():
    lp = pd.read_csv(RES_DIR / "language_wise_results.csv")
    sub = lp[(lp["mode"] == "joint_len_ctrl") & (lp["model"].isin(["MiniLM_Exp1_s42", "XLM-R_E7", "C4_len_only_gbr"]))].copy()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=sub, x="language_pair", y="match_acc", hue="model", ax=ax)
    ax.axhline(0.50, color="crimson", linestyle="--", linewidth=1.2)
    ax.set_title("Per-Language 2x2 Matching Accuracy (Joint-Length-Controlled)")
    ax.set_ylabel("Matching Accuracy")
    ax.set_ylim(0.30, 0.85)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_language_sensitivity.png", dpi=180)
    plt.close(fig)


def fig6_residual_info():
    res = pd.read_csv(RES_DIR / "residual_quality.csv")
    sub = res[res["dataset"] == "val_1200_matched"].copy()
    melted = sub.melt(id_vars="model", value_vars=["raw_pearson_r", "residual_pearson_r"],
                      var_name="Metric", value_name="Correlation")
    melted["Metric"] = melted["Metric"].map({"raw_pearson_r": "Raw Pearson r(Y, Q)", "residual_pearson_r": "Residual r(Y_res, Q_res)"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=melted, x="model", y="Correlation", hue="Metric", ax=axes[0])
    axes[0].set_title("Raw vs Length+LP Residualized Correlation (N=1,200)")
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=sub, x="model", y="incremental_r2_over_nuisance", color="#55a868", ax=axes[1])
    axes[1].set_title("Incremental R^2 Beyond Length+LP Nuisance Model")
    axes[1].set_ylabel("Incremental Held-Out R^2")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residual_predictive_information.png", dpi=180)
    plt.close(fig)


def main():
    fig1_matching_by_model()
    fig2_interaction_margins()
    fig3_corr_vs_matching()
    fig4_length_controlled_n1_n10()
    fig5_per_language_sensitivity()
    fig6_residual_info()
    print("Generated all 6 Phase 3 figures in research_v5/figures/")


if __name__ == "__main__":
    main()
