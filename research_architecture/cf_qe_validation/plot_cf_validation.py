"""
Generate cross-architecture comparison plots for CF-QE source-ablation validation.
Reads CSVs in research_architecture/cf_qe_validation/ and saves figures to figures/.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OUT_FIG = "research_architecture/cf_qe_validation/figures"
os.makedirs(OUT_FIG, exist_ok=True)

df = pd.read_csv("research_architecture/cf_qe_validation/source_ablation_results.csv")
lp = pd.read_csv("research_architecture/cf_qe_validation/language_pair_results.csv")

COND_ORDER = ["Original", "Target_Only", "Shuffled_Source", "Source_Masked", "Source_Length_Ctrl"]
COND_LABELS = ["Original\n(Src+MT)", "Target-Only\n(Empty Src)", "Shuffled\nSource", "Masked\nSource", "Length\nControl"]
COLORS = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]

# Figure 1: Probe300 Cross-Architecture Comparison (Pooled r, Seen r, Unseen r, MAE)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
p300 = df[df["Split"] == "Probe300"].copy()

# Aggregate MiniLM 3 seeds on Probe300
minilm_300 = p300[p300["Family"] == "MiniLM-L12"].groupby("Condition")[["Pearson_r", "Seen_r", "Unseen_r", "MAE"]].agg(["mean", "std"])
e6_300 = p300[p300["Model"] == "E6_XLMR_Base"].set_index("Condition")
ck_300 = p300[p300["Model"] == "COMETKiwi_InfoXLM_L"].set_index("Condition")

models_labels = ["MiniLM-L12 (3-seed mean)", "E6 XLM-R-Base", "COMETKiwi (InfoXLM-L)"]
x = np.arange(len(models_labels))
width = 0.15

metrics = [
    ("Pearson_r", "Pooled Pearson r (Probe300)", axes[0, 0]),
    ("Seen_r", "Seen (en-X) Pearson r (Probe300)", axes[0, 1]),
    ("Unseen_r", "Unseen (X-en) Pearson r (Probe300)", axes[1, 0]),
    ("MAE", "Mean Absolute Error (MAE, Probe300)", axes[1, 1]),
]

for col, title, ax in metrics:
    for i, cond in enumerate(COND_ORDER):
        vals = [
            minilm_300.loc[cond, (col, "mean")],
            e6_300.loc[cond, col],
            ck_300.loc[cond, col],
        ]
        errs = [
            minilm_300.loc[cond, (col, "std")],
            0.0,
            0.0,
        ]
        offset = (i - 2) * width
        ax.bar(x + offset, vals, width, yerr=errs, capsize=3, label=COND_LABELS[i].replace("\n", " "), color=COLORS[i], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models_labels, fontsize=9.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    if col != "MAE":
        ax.axhline(0, color="black", linewidth=0.8)

axes[0, 0].legend(loc="upper left", fontsize=8, ncol=2)
plt.suptitle("Cross-Architecture Source-Ablation Comparison (Probe300, N=300)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"{OUT_FIG}/cross_architecture_probe300.png", dpi=180)
plt.close()

# Figure 2: Pooled Pearson r vs Within-LP Macro Avg Pearson r (The Simpson's Paradox Confound)
fig, ax = plt.subplots(figsize=(10.5, 5.5))
pairs = [
    ("MiniLM s42\n(Full2443)", "MiniLM_v22_s42", "Full2443"),
    ("E6 XLM-R\n(Full2443)", "E6_XLMR_Base", "Full2443"),
    ("COMETKiwi\n(Probe300)", "COMETKiwi_InfoXLM_L", "Probe300"),
]

plot_conds = ["Original", "Target_Only", "Shuffled_Source", "Source_Masked"]
cond_x = np.arange(len(pairs))
w = 0.18

for i, cond in enumerate(plot_conds):
    pooled_vals = []
    macro_vals = []
    for _, mname, split in pairs:
        pr = df[(df["Model"] == mname) & (df["Split"] == split) & (df["Condition"] == cond)]["Pearson_r"].values[0]
        mr = lp[(lp["Model"] == mname) & (lp["Split"] == split) & (lp["Condition"] == cond)]["Pearson_r"].mean()
        pooled_vals.append(pr)
        macro_vals.append(mr)
    offset = (i - 1.5) * w
    ax.bar(cond_x + offset - w/4, pooled_vals, w/2, color=COLORS[i], alpha=0.9, label=f"{cond} (Pooled r)")
    ax.bar(cond_x + offset + w/4, macro_vals, w/2, color=COLORS[i], alpha=0.45, hatch="//", edgecolor="black", label=f"{cond} (Within-LP Macro r)")

ax.set_xticks(cond_x)
ax.set_xticklabels([p[0] for p in pairs], fontsize=10.5)
ax.set_ylabel("Pearson Correlation (r)", fontsize=10.5)
ax.set_title("Pooled Pearson r vs. Within-LP Macro Avg r: Cross-Pair Pooling Artifact", fontsize=12, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/pooled_vs_within_lp_confound.png", dpi=180)
plt.close()

# Figure 3: Per-LP Pearson r across Conditions (MiniLM_v22_s42 Full2443, E6 Full2443, COMETKiwi Probe300)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5), sharey=True)
for ax, (title, mname, split) in zip(axes, [
    ("MiniLM-L12 v22 s42 (Full2443)", "MiniLM_v22_s42", "Full2443"),
    ("E6 XLM-R-Base (Full2443)", "E6_XLMR_Base", "Full2443"),
    ("COMETKiwi InfoXLM-L (Probe300)", "COMETKiwi_InfoXLM_L", "Probe300"),
]):
    sub = lp[(lp["Model"] == mname) & (lp["Split"] == split)]
    piv = sub.pivot(index="Language_Pair", columns="Condition", values="Pearson_r")
    lps = piv.index.tolist()
    lx = np.arange(len(lps))
    for i, cond in enumerate(plot_conds):
        ax.plot(lx, piv[cond].values, marker="o", linewidth=1.8, color=COLORS[i], label=cond)
    ax.set_xticks(lx)
    ax.set_xticklabels(lps, rotation=45, fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.axvline(5.5, color="red", linewidth=1.0, linestyle="--", alpha=0.6)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

axes[0].set_ylabel("Within-LP Pearson r", fontsize=10.5)
axes[2].legend(loc="lower left", fontsize=8.5)
plt.suptitle("Per-Language-Pair Pearson r: Seen (en-X) vs Unseen (X-en, right of dashed line)", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(f"{OUT_FIG}/per_lp_source_ablation.png", dpi=180)
plt.close()

print("Saved 3 figures to", OUT_FIG)
