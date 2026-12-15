"""
Generate Figure 3: Per-Language-Pair Pearson Correlation (Seen en->X vs. Unseen X->en).
Saves 350 DPI PNG to ieee_paper_materials/figures/v22_language_performance.png.
Reads exact values from original prediction & metric files (N = 2,443 matched slice).
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
})

# Exact LP order: Seen en->Indic first, then Unseen X->en
lps = ["en-gu", "en-hi", "en-ml", "en-mr", "en-ta", "en-te", "et-en", "ne-en", "si-en"]
lp_labels = ["en→gu\n(210)", "en→hi\n(353)", "en→ml\n(274)", "en→mr\n(425)", "en→ta\n(409)", "en→te\n(196)",
             "et→en\n(196)", "ne→en\n(193)", "si→en\n(187)"]

def get_lp_r(path):
    df = pd.read_csv(path).dropna(subset=["da_true", "da_pred"])
    return {lp: float(stats.pearsonr(g["da_true"], g["da_pred"])[0]) for lp, g in df.groupby("language_pair")}

r_e5 = get_lp_r("results/predictions/e5_uncertainty_preds.csv")
r_e6 = get_lp_r("experiments/csca_qe_v2/results/e6_strong_backbone_preds.csv")
r_exp1 = get_lp_r("experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv")
r_exp2 = get_lp_r("experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_preds.csv")
with open("experiments/csca_qe_v2/results/cometkiwi_matched_eval.json") as f:
    r_ck = json.load(f)["per_language_pearson"]

systems = [
    ("v1 E5 (MiniLM, s42)", r_e5, "#0D9488"),
    ("v2 E6 (XLM-R-Base, s42)", r_e6, "#7C3AED"),
    ("v2.2 Exp1 (MiniLM, s42)", r_exp1, "#1D4ED8"),
    ("v2.2 Exp2 (MiniLM, s42)", r_exp2, "#D97706"),
    ("COMETKiwi (InfoXLM-L 560M, Ext.)", r_ck, "#475569"),
]

fig, ax = plt.subplots(figsize=(11.0, 4.6), dpi=350)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x = np.arange(len(lps))
w = 0.16

# Subtle background shading for Unseen X->en and en->te callout
ax.axvspan(5.5, 8.6, color="#F8FAFC", zorder=0)
ax.axvspan(4.55, 5.45, color="#FEF2F2", zorder=0)
ax.axvline(5.5, color="#64748B", linestyle="--", linewidth=1.2, zorder=1)
ax.axhline(0.0, color="#111827", linewidth=0.8, zorder=1)

for i, (label, r_dict, col) in enumerate(systems):
    vals = [r_dict[lp] for lp in lps]
    offset = (i - 2) * w
    ax.bar(x + offset, vals, w, color=col, alpha=0.90, label=label, zorder=3)

# Annotate en->te low correlation values cleanly without overlapping adjacent bars
ax.annotate("en→te (Low r across all models:\nExp1=-0.016, E5=0.039,\nE6=0.040, COMETKiwi=0.167)",
            xy=(5.0, 0.18), xytext=(4.85, 0.72),
            ha="center", va="center", fontsize=6.9, color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.9), zorder=5)

ax.text(2.1, 0.85, "Seen Training Directions (en → Indic)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1E293B")
ax.text(7.0, 0.85, "Unseen Reverse Directions (X → en)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1E293B")

ax.set_xticks(x)
ax.set_xticklabels(lp_labels, fontsize=8.2)
ax.set_ylabel("Within-Language Pearson r", fontsize=9.5, fontweight="bold")
ax.set_ylim(-0.08, 0.90)
ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=True, fontsize=7.6)

plt.tight_layout(pad=0.6)
plt.savefig("ieee_paper_materials/figures/v22_language_performance.png", dpi=350, facecolor="white")
plt.close()
print("Saved v22_language_performance.png")
