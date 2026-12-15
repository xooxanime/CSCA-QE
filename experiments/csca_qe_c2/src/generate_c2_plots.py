"""
Generate all 7 required diagnostic & evaluation plots for CSCA-QE C2.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

C2_DIR = "experiments/csca_qe_c2"
FIG_DIR = os.path.join(C2_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def main():
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#CBD5E1"})
    df_comp = pd.read_csv(os.path.join(C2_DIR, "comparison_results.csv"))
    df_lp = pd.read_csv(os.path.join(C2_DIR, "language_pair_results.csv"))
    df_rep = pd.read_csv(os.path.join(C2_DIR, "representation_analysis.csv"))

    # Load seed 42 reps for distribution plots
    reps = np.load(os.path.join(C2_DIR, "representations/reps_s42.npz"), allow_pickle=True)
    Z_tr = reps["Z_tr"]
    Z_ad, lp_ad = reps["Z_ad"], reps["lp_ad"]
    Z_ev, lp_ev = reps["Z_ev"], reps["lp_ev"]

    # 1. Original vs Adapted Representation Distributions (PCA 2D: train vs ne-en raw vs ne-en E1/CORAL)
    pca = PCA(n_components=2, random_state=42).fit(Z_tr)
    p_tr = pca.transform(Z_tr[:400])
    z_ne_raw = Z_ev[lp_ev == "ne-en"]
    mu_s, mu_t = Z_tr.mean(axis=0), Z_ad[lp_ad == "ne-en"].mean(axis=0)
    z_ne_e1 = (z_ne_raw - mu_t) + mu_s
    p_ne_raw = pca.transform(z_ne_raw)
    p_ne_e1 = pca.transform(z_ne_e1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ax.scatter(p_tr[:, 0], p_tr[:, 1], alpha=0.35, s=14, color="#1B365D", label="Source Train (en-X, DA=76.1)")
    ax.scatter(p_ne_raw[:, 0], p_ne_raw[:, 1], alpha=0.55, s=18, color="#DC2626", label="Unseen ne-en Raw (DA=36.4)")
    ax.scatter(p_ne_e1[:, 0], p_ne_e1[:, 1], alpha=0.55, s=18, color="#0F766E", marker="^", label="ne-en After E1 Mean-Centering")
    ax.set_title("Original vs. Adapted Representations (PCA Projection, Seed 42)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_original_vs_adapted_distributions.png"), dpi=200)
    plt.close()

    # 2. Source vs Target Covariance Mismatch & Mean Distance
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    cols = ["#0F766E" if s else "#DC2626" for s in df_rep["Seen_in_Train"]]
    axes[0].bar(df_rep["Language_Pair"], df_rep["Cov_Frob_Mismatch"], color=cols)
    axes[0].set_title("Source-Target Covariance Frobenius Mismatch")
    axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(df_rep["Language_Pair"], df_rep["Mean_L2_Dist"], color=cols)
    axes[1].set_title("Source-Target Mean L2 Distance (Teal=Seen, Red=Unseen)")
    axes[1].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_covariance_mismatch.png"), dpi=200)
    plt.close()

    # 3. Per-Language-Pair Pearson Comparison (E0 vs E1 vs CORAL vs E6_full_c2)
    sel_methods = ["E0_baseline", "E1_mean_center", "CORAL", "E6_full_c2"]
    sub_lp = df_lp[df_lp["Method"].isin(sel_methods)].groupby(["Method", "Language_Pair"])["Pearson_r"].mean().unstack("Method")[sel_methods]
    ax = sub_lp.plot(kind="bar", figsize=(10.5, 4.2), width=0.75, color=["#1B365D", "#0F766E", "#D97706", "#9D174D"])
    ax.axhline(0, color="black", lw=0.7)
    ax.set_title("Per-Language-Pair Pearson r (3-Seed Mean): E0 vs. Adaptation Methods")
    ax.set_ylabel("Pearson r"); ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_per_lp_pearson_comparison.png"), dpi=200)
    plt.close()

    # 4. Per-Language-Pair MAE Comparison
    sub_mae = df_lp[df_lp["Method"].isin(sel_methods)].groupby(["Method", "Language_Pair"])["MAE"].mean().unstack("Method")[sel_methods]
    ax = sub_mae.plot(kind="bar", figsize=(10.5, 4.2), width=0.75, color=["#1B365D", "#0F766E", "#D97706", "#9D174D"])
    ax.set_title("Per-Language-Pair MAE (3-Seed Mean): E0 vs. Adaptation Methods")
    ax.set_ylabel("MAE (lower is better)"); ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_per_lp_mae_comparison.png"), dpi=200)
    plt.close()

    # 5. Adaptation Method Comparison (Pooled vs Seen vs Unseen Pearson)
    df_c = df_comp.sort_values("Pooled_r_Mean", ascending=True)
    y = np.arange(len(df_c))
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    ax.barh(y - 0.22, df_c["Pooled_r_Mean"], height=0.22, color="#1B365D", label="Pooled r")
    ax.barh(y, df_c["Seen_r_Mean"], height=0.22, color="#0F766E", label="Seen en-X r")
    ax.barh(y + 0.22, df_c["Unseen_r_Mean"], height=0.22, color="#DC2626", label="Unseen X-en r")
    ax.set_yticks(y); ax.set_yticklabels(df_c["Method"], fontsize=8)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_title("Adaptation Method Comparison (3-Seed Mean Pearson r)")
    ax.set_xlabel("Pearson r"); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_adaptation_method_comparison.png"), dpi=200)
    plt.close()

    # 6. Representation Drift vs Pooled Pearson
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    ax.scatter(df_comp["Mean_Drift"], df_comp["Pooled_r_Mean"], s=70, color="#1B365D")
    for _, r in df_comp.iterrows():
        ax.annotate(r["Method"], (r["Mean_Drift"] + 0.15, r["Pooled_r_Mean"] + 0.004), fontsize=7)
    ax.set_xlabel("Mean L2 Representation Drift ||z_adapted - z_raw||_2")
    ax.set_ylabel("3-Seed Mean Pooled Pearson r")
    ax.set_title("Representation Drift vs. Pooled QE Correlation (Higher Drift Hurts)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "6_representation_drift.png"), dpi=200)
    plt.close()

    # 7. Ablation Comparison (E0, E1, E2, E3, E4, E5, E6)
    abl_order = ["E0_baseline", "E1_mean_center", "E2_var_norm", "E3_reg_whiten", "E4_outlier_rem", "E5_center_whiten", "E6_full_c2"]
    df_a = df_comp.set_index("Method").loc[abl_order].reset_index()
    x = np.arange(len(df_a))
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=200)
    ax.bar(x - 0.2, df_a["Pooled_r_Mean"], 0.2, yerr=df_a["Pooled_r_Std"], capsize=3, color="#1B365D", label="Pooled r")
    ax.bar(x, df_a["Macro_r_Mean"], 0.2, color="#0F766E", label="Macro r")
    ax.bar(x + 0.2, df_a["Unseen_r_Mean"], 0.2, color="#DC2626", label="Unseen X-en r")
    ax.set_xticks(x); ax.set_xticklabels(df_a["Method"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Pearson r"); ax.set_title("C2 Component Ablation Comparison (3-Seed Mean)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_ablation_comparison.png"), dpi=200)
    plt.close()

    print("All 7 C2 plots generated successfully!")

if __name__ == "__main__":
    main()
