"""
Generate Figure 1: CSCA-QE v2.2 Architecture Diagram (Exp1 vs. Exp2).
Saves 350 DPI PNG to ieee_paper_materials/figures/v22_architecture.png.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
})

fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=350)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 5.2)
ax.axis("off")

def draw_box(x, y, w, h, text, fc, ec, lw=1.4, fontsize=8.0, bold=False, ls="-"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color="#111827", linespacing=1.25)

def arrow(x1, y1, x2, y2, color="#1F2937", ls="-", lw=1.4, label=None, lx=0, ly=0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0)
    )
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                fontsize=7.2, color=color, ha="center", va="center", fontweight="bold")

# 1. Input & Encoder
draw_box(0.20, 2.15, 1.85, 1.35,
         "Input Pair (src, mt)\n[CLS] src [SEP] mt [SEP]\nmax_len = 128\n\n(Train: LP-Balanced\nWeightedRandomSampler)",
         fc="#EFF6FF", ec="#1D4ED8")

draw_box(2.45, 2.25, 2.10, 1.15,
         "Shared Cross-Encoder\nMiniLM-L12 (118M, d=384)\n[v2 E6/E7: XLM-R-Base]\n\nToken States H in R^(BxLxd)",
         fc="#F0FDF4", ec="#15803D", bold=False)

arrow(2.11, 2.82, 2.39, 2.82)

# 2. Sentence Branch (Top)
draw_box(4.95, 3.65, 2.05, 0.95,
         "Attention Pooling (v2.2)\nalpha_t = softmax(w_a^T h_t M_t)\nz = sum(alpha_t h_t) in R^d",
         fc="#FEFCE8", ec="#A16207")

draw_box(7.35, 3.65, 2.90, 0.95,
         "Sentence Head (MLP -> Sigmoid)\nExp1: y_hat = 100 * mu_norm (DA [0,100])\nExp2: (mu_norm, log sigma^2 in [-5, 5])",
         fc="#EEF2FF", ec="#4338CA")

arrow(4.61, 3.10, 4.90, 3.95)
arrow(7.06, 4.12, 7.29, 4.12)

# 3. Token Branch (Bottom)
draw_box(4.95, 1.15, 2.05, 0.95,
         "Token Masking\nValid MT tokens only:\ntarget != -100 & M_t = 1",
         fc="#FEFCE8", ec="#A16207")

draw_box(7.35, 1.15, 2.90, 0.95,
         "Token Error Head (OK=0, BAD=1)\nMLP(H) -> L_tok in R^(BxLx2)\n(Eval: Temp T + Val Threshold tau*)",
         fc="#FDF2F8", ec="#BE185D")

arrow(4.61, 2.55, 4.90, 1.62)
arrow(7.06, 1.62, 7.29, 1.62)

# 4. Training-Only Objectives (Dashed)
draw_box(7.35, 2.40, 2.90, 1.00,
         "Exp2-Only Objectives (Disabled in Exp1)\n"
         "• Adaptive Consistency (w=0.15): sg[p(BAD)],\n"
         "  sqrt(p_w), sg[w_unc], gate sigma(theta_g)\n"
         "• Within-LP Z-Score Ranking (w=0.20, dz>0.20)",
         fc="#FFF7ED", ec="#C2410C", ls="--", fontsize=7.3)

draw_box(4.95, 2.45, 2.05, 0.85,
         "Task Regression & Token Losses\n"
         "Exp1: SmoothL1(w=20) + Focal(w=2)\n"
         "Exp2: HeteroNLL(w=25) + Focal(w=2)",
         fc="#F8FAFC", ec="#475569", ls="--", fontsize=7.4)

# Dashed gradient/loss arrows
arrow(8.80, 3.59, 8.80, 3.46, color="#C2410C", ls="--", lw=1.3)
arrow(8.80, 2.16, 8.80, 2.34, color="#C2410C", ls="--", lw=1.3, label="stop_grad", lx=0.48, ly=0.0)
arrow(7.30, 3.80, 7.06, 3.20, color="#475569", ls="--", lw=1.2)
arrow(7.30, 1.95, 7.06, 2.50, color="#475569", ls="--", lw=1.2)

# Legend strip at bottom
ax.plot([0.35, 0.85], [0.42, 0.42], color="#1F2937", lw=1.5, ls="-")
ax.text(0.95, 0.42, "Inference & Forward Data Flow", va="center", fontsize=8.0, color="#1F2937")
ax.plot([3.35, 3.85], [0.42, 0.42], color="#C2410C", lw=1.4, ls="--")
ax.text(3.95, 0.42, "Training-Only Loss / Stop-Gradient Pathways (Exp1 vs. Exp2)", va="center", fontsize=8.0, color="#1F2937")

plt.tight_layout(pad=0.3)
plt.savefig("ieee_paper_materials/figures/v22_architecture.png", dpi=350, facecolor="white")
plt.close()
print("Saved v22_architecture.png")
