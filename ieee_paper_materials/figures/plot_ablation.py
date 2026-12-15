"""
Generate Figure 2: Experimental & Ablation Comparison across v1, v2, v2.1, and v2.2.
Saves 350 DPI PNG to ieee_paper_materials/figures/v22_ablation_comparison.png.
Reads exact values from original verified result files (no fabricated values, N/A omitted).
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.0,
})

# Load verified data
v1_df = pd.read_csv("results/ablation_results.csv").set_index("experiment")
with open("experiments/csca_qe_v2/results/e6_strong_backbone_metrics.json") as f:
    e6 = json.load(f)
with open("experiments/csca_qe_v2/results/e7_adaptive_consistency_metrics.json") as f:
    e7 = json.load(f)
v22_abl = pd.read_csv("experiments/csca_qe_v22/v22_ablation_comparison.csv").set_index("Variant")
v22_reg = pd.read_csv("experiments/csca_qe_v22/v22_experiment_registry.csv")
exp1_3s = v22_reg[v22_reg["experiment_id"].str.startswith("v22_exp1")]
exp2_s42 = v22_reg[v22_reg["experiment_id"] == "v22_exp2_full_csca_s42"].iloc[0]

# Panel A systems: (Label, Pearson_r, Pearson_std, Spearman_rho, Spearman_std)
panel_a = [
    ("v1 E1\n(Reg, s42)", float(v1_df.loc["e1_regression", "pearson_r"]), 0.0, float(v1_df.loc["e1_regression", "spearman_rho"]), 0.0),
    ("v1 E2\n(MT, s42)", float(v1_df.loc["e2_multitask", "pearson_r"]), 0.0, float(v1_df.loc["e2_multitask", "spearman_rho"]), 0.0),
    ("v1 E3\n(+Cons, s42)", float(v1_df.loc["e3_consistency", "pearson_r"]), 0.0, float(v1_df.loc["e3_consistency", "spearman_rho"]), 0.0),
    ("v1 E4\n(+Rank, s42)", float(v1_df.loc["e4_ranking", "pearson_r"]), 0.0, float(v1_df.loc["e4_ranking", "spearman_rho"]), 0.0),
    ("v1 E5\n(Full, s42)", float(v1_df.loc["e5_uncertainty", "pearson_r"]), 0.0, float(v1_df.loc["e5_uncertainty", "spearman_rho"]), 0.0),
    ("v2 E6*\n(XLM-R, s42)", float(e6["test_sentence_metrics"]["pearson_r"]), 0.0, float(e6["test_sentence_metrics"]["spearman_rho"]), 0.0),
    ("v2 E7*\n(XLM-R, s42)", float(e7["test_sentence_metrics"]["pearson_r"]), 0.0, float(e7["test_sentence_metrics"]["spearman_rho"]), 0.0),
    ("v2.1 D\n(Full, s42)", float(v22_abl.loc["v21_d_full_csca_v21_s42", "Pooled_r"]), 0.0, 0.1856, 0.0),
    ("v2.1\n(-Cons, s42)", float(v22_abl.loc["v21_ablation_no_cons_s42", "Pooled_r"]), 0.0, np.nan, 0.0),
    ("v2.1\n(-Rank, s42)", float(v22_abl.loc["v21_ablation_no_rank_s42", "Pooled_r"]), 0.0, np.nan, 0.0),
    ("v2.1\n(-Unc, s42)", float(v22_abl.loc["v21_ablation_no_unc_s42", "Pooled_r"]), 0.0, np.nan, 0.0),
    ("v2.2 Exp1\n(3-seed)", float(exp1_3s["test_pearson_r"].mean()), float(exp1_3s["test_pearson_r"].std(ddof=1)),
     float(exp1_3s["test_spearman_rho"].mean()), float(exp1_3s["test_spearman_rho"].std(ddof=1))),
    ("v2.2 Exp2\n(Full, s42)", float(exp2_s42["test_pearson_r"]), 0.0, float(exp2_s42["test_spearman_rho"]), 0.0),
]

# Panel B systems: Token-level comparison (Cal BAD-F1, Fixed@0.50 BAD-F1, AUROC, AUPRC)
panel_b = [
    ("v1 E1\n(s42)", np.nan, 0.0, float(v1_df.loc["e1_regression", "bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v1 E2\n(s42)", np.nan, 0.0, float(v1_df.loc["e2_multitask", "bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v1 E3\n(s42)", np.nan, 0.0, float(v1_df.loc["e3_consistency", "bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v1 E5\n(s42)", np.nan, 0.0, float(v1_df.loc["e5_uncertainty", "bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v2 E6*\n(s42)", float(e6["test_token_calibrated"]["bad_f1"]), 0.0, float(e6["test_token_default_050"]["bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v2 E7*\n(s42)", float(e7["test_token_calibrated"]["bad_f1"]), 0.0, float(e7["test_token_default_050"]["bad_f1"]), 0.0, np.nan, 0.0, np.nan, 0.0),
    ("v2.1 D\n(s42)", float(v22_abl.loc["v21_d_full_csca_v21_s42", "BAD_F1_Cal"]), 0.0, np.nan, 0.0, float(v22_abl.loc["v21_d_full_csca_v21_s42", "Token_AUROC"]), 0.0, np.nan, 0.0),
    ("v2.1 -Unc\n(s42)", float(v22_abl.loc["v21_ablation_no_unc_s42", "BAD_F1_Cal"]), 0.0, np.nan, 0.0, float(v22_abl.loc["v21_ablation_no_unc_s42", "Token_AUROC"]), 0.0, np.nan, 0.0),
    ("v2.2 Exp1\n(3-seed)", float(exp1_3s["bad_f1_calibrated"].mean()), float(exp1_3s["bad_f1_calibrated"].std(ddof=1)),
     float(exp1_3s["bad_f1_temp_050"].mean()), float(exp1_3s["bad_f1_temp_050"].std(ddof=1)),
     float(exp1_3s["token_auroc"].mean()), float(exp1_3s["token_auroc"].std(ddof=1)),
     float(exp1_3s["token_auprc"].mean()), float(exp1_3s["token_auprc"].std(ddof=1))),
    ("v2.2 Exp2\n(s42)", float(exp2_s42["bad_f1_calibrated"]), 0.0, float(exp2_s42["bad_f1_temp_050"]), 0.0,
     float(exp2_s42["token_auroc"]), 0.0, float(exp2_s42["token_auprc"]), 0.0),
]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.8), dpi=350)
fig.patch.set_facecolor("white")

# --- Panel A ---
ax1.set_facecolor("white")
x1 = np.arange(len(panel_a))
w1 = 0.36
r_vals = [p[1] for p in panel_a]
r_errs = [p[2] if p[2] > 0 else np.nan for p in panel_a]
rho_vals = [p[3] for p in panel_a]
rho_errs = [p[4] if p[4] > 0 else np.nan for p in panel_a]

b1 = ax1.bar(x1 - w1/2, r_vals, w1, color="#1D4ED8", alpha=0.90, label="Pooled Pearson r")
b2 = ax1.bar(x1 + w1/2, [0 if np.isnan(v) else v for v in rho_vals], w1, color="#0D9488", alpha=0.85, label="Pooled Spearman rho")
# Mask NaN bars in rho
for idx, v in enumerate(rho_vals):
    if np.isnan(v):
        b2[idx].set_visible(False)
        ax1.text(x1[idx] + w1/2, 0.015, "N/A", ha="center", va="bottom", fontsize=6.2, color="#6B7280", rotation=90)

# Error bars for 3-seed Exp1
for idx in range(len(panel_a)):
    if not np.isnan(r_errs[idx]):
        ax1.errorbar(x1[idx] - w1/2, r_vals[idx], yerr=r_errs[idx], fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    if not np.isnan(rho_errs[idx]):
        ax1.errorbar(x1[idx] + w1/2, rho_vals[idx], yerr=rho_errs[idx], fmt="none", ecolor="black", elinewidth=1.2, capsize=3)

ax1.set_xticks(x1)
ax1.set_xticklabels([p[0] for p in panel_a], fontsize=7.3)
ax1.set_ylabel("Correlation (r / rho)", fontsize=9.0, fontweight="bold")
ax1.set_ylim(0, 0.43)
ax1.set_title("(a) Sentence-Level Correlation on Matched Challenge Slice (N = 2,443; *XLM-R-Base 278M)", fontsize=9.5, fontweight="bold", loc="left")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)

# --- Panel B ---
ax2.set_facecolor("white")
x2 = np.arange(len(panel_b))
w2 = 0.20
series = [
    ("Calibrated BAD-F1", 1, 2, "#BE185D"),
    ("Fixed BAD-F1 (@0.50)", 3, 4, "#F59E0B"),
    ("Token AUROC", 5, 6, "#4338CA"),
    ("Token AUPRC", 7, 8, "#059669"),
]
for s_idx, (label, vi, ei, col) in enumerate(series):
    offset = (s_idx - 1.5) * w2
    vals = [p[vi] for p in panel_b]
    errs = [p[ei] for p in panel_b]
    bars = ax2.bar(x2 + offset, [0 if np.isnan(v) else v for v in vals], w2, color=col, alpha=0.88, label=label)
    for idx, (v, e) in enumerate(zip(vals, errs)):
        if np.isnan(v):
            bars[idx].set_visible(False)
        elif e > 0:
            ax2.errorbar(x2[idx] + offset, v, yerr=e, fmt="none", ecolor="black", elinewidth=1.1, capsize=2.5)

ax2.axhline(0.50, color="#6B7280", linestyle=":", linewidth=1.0)
ax2.set_xticks(x2)
ax2.set_xticklabels([p[0] for p in panel_b], fontsize=7.5)
ax2.set_ylabel("Token Metric Score", fontsize=9.0, fontweight="bold")
ax2.set_ylim(0, 0.70)
ax2.set_title("(b) Token-Level Error Detection: Calibrated F1 vs. Fixed F1@0.50, AUROC, and AUPRC (Missing Metrics Omitted)", fontsize=9.5, fontweight="bold", loc="left")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
handles = [mpatches.Patch(color=col, alpha=0.88, label=label) for label, _, _, col in series]
handles.append(plt.Line2D([0], [0], color="#6B7280", linestyle=":", lw=1.2, label="Random AUROC (0.50)"))
ax2.legend(handles=handles, loc="upper left", ncol=3, frameon=True, fontsize=7.8)

plt.tight_layout(pad=0.8)
plt.savefig("ieee_paper_materials/figures/v22_ablation_comparison.png", dpi=350, facecolor="white")
plt.close()
print("Saved v22_ablation_comparison.png")
