"""
Generate all 5 required Phase 1 diagnostic figures in research_v3/figures/:
1. token_correlation_heatmap.png
2. benefit_distribution.png
3. oracle_comparison.png
4. per_language_analysis.png
5. prediction_error_analysis.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "research_v3" / "predictions"
RES_DIR = ROOT / "research_v3" / "results"
FIG_DIR = ROOT / "research_v3" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.0)


def fig1_token_correlation_heatmap():
    lp_df = pd.read_csv(RES_DIR / "token_per_language_corrs.csv")
    pivot = lp_df.pivot(index="feature", columns="language_pair", values="partial_r_da_ctrl_qs")
    pivot = pivot.drop(index=["raw_pred_score"], errors="ignore")
    fig, ax = plt.subplots(figsize=(9, 6.2))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdBu_r", center=0.0, vmin=-0.35, vmax=0.35, ax=ax, cbar_kws={"label": "Partial Pearson r (DA | Qs)"})
    ax.set_title("Partial Correlation of Token & Length Features with Human DA\n(Controlling for Sentence Prediction Qs; Full Val, N=3,050)")
    ax.set_xlabel("Language Pair")
    ax.set_ylabel("Inference-Time Feature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "token_correlation_heatmap.png", dpi=180)
    plt.close(fig)


def fig2_benefit_distribution():
    odf = pd.read_csv(PRED_DIR / "oracle_predictions.csv")
    b = odf["benefit_tok_ridge"].values
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(b, bins=60, color="#3b6ea5", alpha=0.82, edgecolor="white")
    axes[0].axvline(0.0, color="crimson", linestyle="--", linewidth=1.8, label="Zero benefit")
    axes[0].axvline(np.mean(b), color="darkorange", linestyle="-", linewidth=1.8, label=f"Mean = {np.mean(b):+.2f}")
    axes[0].set_title("Distribution of Correction Benefit\n(Token-Only Ridge, OOF Val)")
    axes[0].set_xlabel("Benefit B = |Y - Qs| - |Y - Qc|  (DA points)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    pct_pos = 100.0 * np.mean(b > 1e-9)
    pct_neg = 100.0 * np.mean(b < -1e-9)
    q_vals = np.quantile(b, [0.05, 0.25, 0.50, 0.75, 0.95])
    sns.boxplot(x=odf["language_pair"], y=odf["benefit_tok_ridge"], ax=axes[1], color="#7aa6c2", showfliers=False)
    axes[1].axhline(0.0, color="crimson", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Per-Language Benefit (No Outliers)\nOverall: {pct_pos:.1f}% Beneficial | {pct_neg:.1f}% Harmful")
    axes[1].set_xlabel("Language Pair")
    axes[1].set_ylabel("Benefit B (DA points)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "benefit_distribution.png", dpi=180)
    plt.close(fig)


def fig3_oracle_comparison():
    bdf = pd.read_csv(RES_DIR / "benefit_pilot_results.csv")
    order = [
        "E1_original_Qs", "E2_sent_only_recal", "E2b_sent_len_lp_recal",
        "E3_fixed_fusion", "E4_always_correct_Qc", "E5_sigmoid_fusion",
        "E6_binary_logreg", "E7a_benefit_ridge", "E7b_benefit_gbr", "E7c_benefit_mlp",
        "E9a_benefit_ridge_notok", "E10a_benefit_ridge_shuffled",
        "E8_oracle_UPPER_BOUND",
    ]
    labels = [
        "E1: Orig Qs", "E2: Sent Recal", "E2b: Sent+Len+LP",
        "E3: Fixed Fusion", "E4: Always Qc", "E5: Sigmoid Fusion",
        "E6: Binary LogReg", "E7a: Benefit Ridge", "E7b: Benefit GBR", "E7c: Benefit MLP",
        "E9a: No-Token Benefit", "E10a: Shuffled Tokens",
        "E8: Oracle (Upper Bd)*",
    ]
    agg = bdf.groupby("method")["mae"].agg(["mean", "std"]).reindex(order)
    colors = ["#4c72b0"] * 12 + ["#c44e52"]
    colors[1] = "#55a868"
    colors[2] = "#55a868"
    colors[7] = "#dd8452"
    colors[8] = "#dd8452"
    colors[9] = "#dd8452"

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y_pos = np.arange(len(order))
    ax.barh(y_pos, agg["mean"].values, xerr=agg["std"].fillna(0).values, color=colors, alpha=0.88, capsize=3)
    for i, (m, s) in enumerate(zip(agg["mean"].values, agg["std"].fillna(0).values)):
        ax.text(m + s + 0.08, i, f"{m:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Fold MAE (DA points, lower is better) — 3-Seed Mean ± Std")
    ax.set_title("Exploratory Benefit-Aware Pilot vs Baselines (Source-Grouped 5-Fold CV, Val N=3,050)\n*Oracle uses ground-truth Y and is a diagnostic upper bound only")
    ax.set_xlim(min(agg["mean"].min() - 1.5, 10.0), agg["mean"].max() + 1.8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "oracle_comparison.png", dpi=180)
    plt.close(fig)


def fig4_per_language_analysis():
    lp_df = pd.read_csv(RES_DIR / "per_language_results.csv")
    keep = ["E1_original_Qs", "E2b_sent_len_lp_recal", "E4_always_correct_Qc", "E7a_benefit_ridge", "E8_oracle_UPPER_BOUND"]
    sub = lp_df[lp_df["method"].isin(keep)].copy()
    name_map = {
        "E1_original_Qs": "E1: Orig Qs",
        "E2b_sent_len_lp_recal": "E2b: Sent+Len+LP",
        "E4_always_correct_Qc": "E4: Always Qc",
        "E7a_benefit_ridge": "E7a: Benefit Ridge",
        "E8_oracle_UPPER_BOUND": "E8: Oracle (UB)*",
    }
    sub["Method"] = sub["method"].map(name_map)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.barplot(data=sub, x="language_pair", y="mae", hue="Method", ax=axes[0])
    axes[0].set_title("Per-Language MAE (Seed 42, OOF Val)")
    axes[0].set_xlabel("Language Pair")
    axes[0].set_ylabel("MAE (lower is better)")
    axes[0].legend(fontsize=8, loc="upper left")

    sns.barplot(data=sub, x="language_pair", y="pearson_r", hue="Method", ax=axes[1])
    axes[1].set_title("Per-Language Pearson r (Seed 42, OOF Val)")
    axes[1].set_xlabel("Language Pair")
    axes[1].set_ylabel("Pearson r (higher is better)")
    axes[1].axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_language_analysis.png", dpi=180)
    plt.close(fig)


def fig5_prediction_error_analysis():
    tf = pd.read_csv(PRED_DIR / "token_features.csv")
    tf = tf[tf["has_da"] & tf["mean_bad_prob"].notna()].copy()
    bp = pd.read_csv(PRED_DIR / "benefit_predictions.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    # Panel A: Qs vs DA
    axes[0].scatter(tf["raw_pred_score"], tf["da_mean"], alpha=0.22, s=12, color="#3b6ea5")
    axes[0].plot([0, 100], [0, 100], color="crimson", linestyle="--", linewidth=1.2)
    axes[0].set_title("Raw Qs vs Human DA\n(Full Val, N=3,050)")
    axes[0].set_xlabel("Predicted Sentence Score Qs")
    axes[0].set_ylabel("Human DA Score Y")

    # Panel B: mean_bad_prob vs signed residual Y - Qs
    resid = tf["da_mean"] - tf["raw_pred_score"]
    axes[1].scatter(tf["mean_bad_prob"], resid, alpha=0.22, s=12, color="#55a868")
    axes[1].axhline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    m, b = np.polyfit(tf["mean_bad_prob"], resid, 1)
    xs = np.linspace(tf["mean_bad_prob"].min(), tf["mean_bad_prob"].max(), 50)
    axes[1].plot(xs, m * xs + b, color="darkorange", linewidth=2.0, label=f"Slope = {m:.1f}")
    axes[1].set_title("Mean Token BAD Prob vs Residual (Y - Qs)")
    axes[1].set_xlabel("Word-Aggregated Mean P(BAD)")
    axes[1].set_ylabel("Signed Residual Y - Qs")
    axes[1].legend()

    # Panel C: Predicted benefit vs Actual benefit (Ridge)
    axes[2].scatter(bp["pred_benefit_ridge"], bp["actual_benefit"], alpha=0.22, s=12, color="#dd8452")
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[2].axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    r_b = np.corrcoef(bp["pred_benefit_ridge"], bp["actual_benefit"])[0, 1]
    axes[2].set_title(f"Predicted vs Actual Benefit (Ridge)\nr = {r_b:+.4f}")
    axes[2].set_xlabel("Predicted Benefit B_hat")
    axes[2].set_ylabel("Actual OOF Benefit B")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "prediction_error_analysis.png", dpi=180)
    plt.close(fig)


def main():
    fig1_token_correlation_heatmap()
    fig2_benefit_distribution()
    fig3_oracle_comparison()
    fig4_per_language_analysis()
    fig5_prediction_error_analysis()
    print("Generated all 5 figures in research_v3/figures/")


if __name__ == "__main__":
    main()
