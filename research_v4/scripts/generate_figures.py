"""
Generate all required Phase 2 figures in research_v4/figures/:
1. calibration_comparison.png
2. per_language_calibration.png
3. seed_stability.png
4. shortcut_bilingual_probes.png
5. gradient_and_uncertainty_diagnostics.png
6. missing_annotation_distributions.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "research_v4" / "results"
FIG_DIR = ROOT / "research_v4" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)


def fig1_calibration():
    df = pd.read_csv(RES_DIR / "calibration_comparison.csv")
    keep = [
        "C0_global_mean", "C2_lp_mean", "C4_len_only_gbr", "C5_lp_len_gbr",
        "C6_orig_Qs", "C7_global_affine_Qs", "C8_per_lp_affine_Qs", "C14_hier_partial_pool",
        "C10_Qs_len_gbr", "C11_Qs_len_lp_ridge", "C11_Qs_len_lp_gbr", "C13_Qs_tok_len_lp_gbr"
    ]
    sub = df[df["model"].isin(keep)].set_index("model").loc[keep].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    colors = ["#8c8c8c", "#8c8c8c", "#55a868", "#55a868", "#c44e52", "#4c72b0", "#4c72b0", "#4c72b0", "#dd8452", "#dd8452", "#dd8452", "#8172b3"]
    y = np.arange(len(sub))
    axes[0].barh(y, sub["mae"], color=colors, alpha=0.88)
    for i, v in enumerate(sub["mae"]):
        axes[0].text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sub["model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Out-of-Fold MAE (lower is better)")
    axes[0].set_title("C0–C14 Calibration MAE (5-Fold Source-Grouped CV)")
    axes[0].set_xlim(11.0, 15.6)

    axes[1].barh(y, sub["within_lp_centered_r"], color=colors, alpha=0.88)
    for i, v in enumerate(sub["within_lp_centered_r"]):
        axes[1].text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(sub))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Within-Language Centered Pearson r")
    axes[1].set_title("Within-Language Ranking (Green = No Transformer!)")
    axes[1].set_xlim(-0.12, 0.56)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "calibration_comparison.png", dpi=180)
    plt.close(fig)


def fig2_per_language():
    df = pd.read_csv(RES_DIR / "per_language_metrics.csv")
    keep = ["C6_orig_Qs", "C8_per_lp_affine_Qs", "C14_hier_partial_pool", "C5_lp_len_gbr", "C11_Qs_len_lp_gbr"]
    sub = df[df["model"].isin(keep)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=sub, x="language_pair", y="mae", hue="model", ax=axes[0])
    axes[0].set_title("Per-Language OOF MAE (Val, N=3,050)")
    axes[0].set_ylabel("MAE")
    axes[0].legend(fontsize=8)
    sns.barplot(data=sub, x="language_pair", y="pearson_r", hue="model", ax=axes[1])
    axes[1].set_title("Per-Language OOF Pearson r (Val, N=3,050)")
    axes[1].set_ylabel("Pearson r")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_language_calibration.png", dpi=180)
    plt.close(fig)


def fig3_seed_stability():
    lp_df = pd.read_csv(RES_DIR / "seed_per_language_stability.csv")
    pw_df = pd.read_csv(RES_DIR / "seed_pairwise_agreement.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    melted = lp_df.melt(id_vars="language_pair", value_vars=["s42_bad_da_r", "s43_bad_da_r", "s44_bad_da_r"],
                        var_name="Seed", value_name="Corr(mean_BAD_prob, DA)")
    melted["Seed"] = melted["Seed"].str.replace("_bad_da_r", "")
    sns.barplot(data=melted, x="language_pair", y="Corr(mean_BAD_prob, DA)", hue="Seed", ax=axes[0])
    axes[0].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[0].set_title("Token BAD-Prob Polarity Flips Across Seeds\n(Same Architecture, Different Random Seeds)")
    axes[0].set_ylabel("Pearson r(mean P(BAD), Human DA)")

    pw_m = pw_df.melt(id_vars=["seed_a", "seed_b"], value_vars=["word_prob_pearson_r", "sent_score_pearson_r"],
                      var_name="Level", value_name="Pairwise Pearson r")
    pw_m["Pair"] = "s" + pw_m["seed_a"].astype(str) + " vs s" + pw_m["seed_b"].astype(str)
    pw_m["Level"] = pw_m["Level"].map({"word_prob_pearson_r": "Word Token P(BAD)", "sent_score_pearson_r": "Sentence Score Qs"})
    sns.barplot(data=pw_m, x="Pair", y="Pairwise Pearson r", hue="Level", ax=axes[1])
    axes[1].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[1].set_title("Cross-Seed Agreement: Sentence Head vs Token Head")
    axes[1].set_ylim(-0.3, 1.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "seed_stability.png", dpi=180)
    plt.close(fig)


def fig4_shortcut_and_probes():
    sc = pd.read_csv(RES_DIR / "shortcut_controls.csv")
    bp = pd.read_csv(RES_DIR / "bilingual_sensitivity_probes.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sc_gbr = sc[sc["regressor"] == "gbr"].copy()
    y = np.arange(len(sc_gbr))
    axes[0].barh(y, sc_gbr["mae"], color="#dd8452", alpha=0.88)
    for i, v in enumerate(sc_gbr["mae"]):
        axes[0].text(v + 0.04, i, f"{v:.2f}", va="center", fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sc_gbr["control"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("GBR 5-Fold OOF MAE")
    axes[0].set_title("Feature Shuffling & Removal Controls (Val, N=3,050)")
    axes[0].set_xlim(11.5, 13.8)

    bp_sub = bp[bp["condition"].isin(["B_shuffled_src_same_mt", "C_same_src_shuffled_mt", "F_len_matched_mismatched"])].copy()
    sns.barplot(data=bp_sub, x="condition", y="pair_acc_orig_gt_corrupt", hue="model", ax=axes[1])
    axes[1].axhline(0.50, color="crimson", linestyle="--", linewidth=1.2, label="Random (0.50)")
    axes[1].set_title("Bilingual Sensitivity: P(Q_orig > Q_mismatched)\n(Stratified Val, N=480)")
    axes[1].set_ylabel("Pairwise Discrimination Accuracy")
    axes[1].set_xlabel("Mismatch Condition")
    axes[1].set_ylim(0.40, 1.0)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shortcut_bilingual_probes.png", dpi=180)
    plt.close(fig)


def fig5_grad_and_uncertainty():
    gd = pd.read_csv(RES_DIR / "gradient_diagnostics.csv")
    bp = pd.read_parquet(ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    gd_m = gd.melt(id_vars="module", value_vars=["da_grad_norm", "gate_grad_norm"], var_name="Parameter", value_name="Grad Norm")
    sns.barplot(data=gd_m, x="module", y="Grad Norm", hue="Parameter", ax=axes[0])
    axes[0].set_title("Concordance Gradient Flow Verification (Test 2)")
    axes[0].set_ylabel("L2 Gradient Norm")

    lv = bp["pred_log_var_exp2_s42"].values
    axes[1].hist(lv, bins=40, color="#c44e52", alpha=0.85, edgecolor="white")
    axes[1].axvline(-5.0, color="black", linestyle="--", linewidth=1.5, label="Lower Clamp (-5.0)")
    axes[1].axvline(np.mean(lv), color="navy", linestyle="-", linewidth=1.5, label=f"Mean = {np.mean(lv):.2f}")
    axes[1].set_title("Exp2 Saved log_var Distribution (Val, N=3,081)")
    axes[1].set_xlabel("Predicted log_var (s)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "gradient_and_uncertainty_diagnostics.png", dpi=180)
    plt.close(fig)


def fig6_missing_annotations():
    ms = pd.read_csv(RES_DIR / "missing_label_statistics.csv")
    sub = ms[(ms["split"].isin(["raw_train", "val", "test"])) & (ms["language_pair"] != "ALL")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    sns.barplot(data=sub, x="language_pair", y="wtag_pct", hue="split", ax=axes[0])
    axes[0].set_title("Word-Level Annotation (`wtag`) Coverage by Language Pair")
    axes[0].set_ylabel("% Segments with wtag")

    da_sub = ms[(ms["split"].isin(["raw_train", "proc_train", "val"])) & (ms["language_pair"] == "ALL")].copy()
    da_m = da_sub.melt(id_vars="split", value_vars=["da_mean_wtag", "da_mean_nowtag"], var_name="Group", value_name="Mean Human DA")
    da_m["Group"] = da_m["Group"].map({"da_mean_wtag": "Has wtag", "da_mean_nowtag": "Missing wtag"})
    sns.barplot(data=da_m, x="split", y="Mean Human DA", hue="Group", ax=axes[1])
    axes[1].set_title("Systematic Quality Bias in Missing wtag Supervision")
    axes[1].set_ylim(45, 90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missing_annotation_distributions.png", dpi=180)
    plt.close(fig)


def main():
    fig1_calibration()
    fig2_per_language()
    fig3_seed_stability()
    fig4_shortcut_and_probes()
    fig5_grad_and_uncertainty()
    fig6_missing_annotations()
    print("Generated all 6 Phase 2 figures in research_v4/figures/")


if __name__ == "__main__":
    main()
