"""
Phase 7-11 Analysis, Statistical Validation (B=5,000), CSV Generation, and
7 Publication Figures for CSCA-QE v2.2.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = "experiments/csca_qe_v22"
RES_DIR = os.path.join(OUT_DIR, "results")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def load_preds_std(path: str):
    df = pd.read_csv(path)
    yt_col = "da_mean" if "da_mean" in df.columns else "da_true"
    for cand in ["da_pred_cal", "da_pred", "pred_da", "cometkiwi_pred", "score"]:
        if cand in df.columns:
            yp_col = cand
            break
    else:
        yp_col = df.columns[-1]
    # Keep raw da_pred if available for correlation (affine doesn't change r/rho)
    if "da_pred" in df.columns:
        yp_col = "da_pred"
    return df[["uid", "language_pair", yt_col, yp_col]].rename(columns={yt_col: "da_true", yp_col: "da_pred"})

def run_paired_stratified_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int = 5000, seed: int = 42):
    merged = pd.merge(df_a, df_b, on=["uid", "language_pair"], suffixes=("_base", "_v22"))
    merged = merged.dropna(subset=["da_true_base", "da_pred_base", "da_pred_v22"]).reset_index(drop=True)
    yt = merged["da_true_base"].values
    yp_base = merged["da_pred_base"].values
    yp_v22 = merged["da_pred_v22"].values
    lps = merged["language_pair"].values

    r_base = float(stats.pearsonr(yt, yp_base)[0])
    r_v22 = float(stats.pearsonr(yt, yp_v22)[0])
    rho_base = float(stats.spearmanr(yt, yp_base)[0])
    rho_v22 = float(stats.spearmanr(yt, yp_v22)[0])

    # Paired Cohen's d on absolute errors
    err_base = np.abs(yt - yp_base)
    err_v22 = np.abs(yt - yp_v22)
    diff_err = err_base - err_v22
    cohens_d = float(np.mean(diff_err) / (np.std(diff_err) + 1e-9)) if np.max(np.abs(yp_base)) > 2.0 else 0.0

    rng = np.random.default_rng(seed)
    lp_indices = [np.where(lps == lp)[0] for lp in np.unique(lps)]

    delta_r_boots, delta_rho_boots = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in lp_indices])
        rb = stats.pearsonr(yt[idx], yp_base[idx])[0]
        rv = stats.pearsonr(yt[idx], yp_v22[idx])[0]
        rhob = stats.spearmanr(yt[idx], yp_base[idx])[0]
        rhov = stats.spearmanr(yt[idx], yp_v22[idx])[0]
        delta_r_boots.append(rv - rb)
        delta_rho_boots.append(rhov - rhob)

    delta_r_boots = np.array(delta_r_boots)
    delta_rho_boots = np.array(delta_rho_boots)
    p_r = float(np.mean(delta_r_boots <= 0.0))
    p_rho = float(np.mean(delta_rho_boots <= 0.0))
    return {
        "n": int(len(merged)),
        "r_base": round(r_base, 4),
        "r_v22": round(r_v22, 4),
        "delta_r": round(r_v22 - r_base, 4),
        "ci95_delta_r_low": round(float(np.percentile(delta_r_boots, 2.5)), 4),
        "ci95_delta_r_high": round(float(np.percentile(delta_r_boots, 97.5)), 4),
        "p_value_r": round(p_r, 4),
        "rho_base": round(rho_base, 4),
        "rho_v22": round(rho_v22, 4),
        "delta_rho": round(rho_v22 - rho_base, 4),
        "p_value_rho": round(p_rho, 4),
        "cohens_d_mae": round(cohens_d, 4)
    }

def generate_all_tables_and_figures():
    reg_path = os.path.join(OUT_DIR, "v22_experiment_registry.csv")
    df_v22 = pd.read_csv(reg_path)

    # 1. v22_comparison.csv
    comp_rows = [
        {"System": "COMETKiwi (wmt22-cometkiwi-da)", "Backbone": "InfoXLM-Large (560M)", "Epochs": "-", "Pooled_r": 0.6698, "Pooled_rho": 0.6738, "MAE_Raw": np.nan, "MAE_Cal": np.nan, "Macro_r": 0.6142, "Cross_Lingual_r": 0.9128, "BAD_F1_Cal": np.nan, "Token_AUROC": np.nan, "Unc_Spearman": np.nan},
        {"System": "CSCA-QE v1 (E1 Regression)", "Backbone": "MiniLM-L12", "Epochs": 5, "Pooled_r": 0.1894, "Pooled_rho": 0.2119, "MAE_Raw": 19.96, "MAE_Cal": np.nan, "Macro_r": 0.2463, "Cross_Lingual_r": -0.0191, "BAD_F1_Cal": 0.1188, "Token_AUROC": np.nan, "Unc_Spearman": 0.0000},
        {"System": "CSCA-QE v1 (E2 Multitask)", "Backbone": "MiniLM-L12", "Epochs": 5, "Pooled_r": 0.2017, "Pooled_rho": 0.2270, "MAE_Raw": 19.97, "MAE_Cal": np.nan, "Macro_r": 0.2424, "Cross_Lingual_r": 0.0530, "BAD_F1_Cal": 0.3880, "Token_AUROC": np.nan, "Unc_Spearman": 0.0000},
        {"System": "CSCA-QE v1 (E5 Full)", "Backbone": "MiniLM-L12", "Epochs": 5, "Pooled_r": 0.3176, "Pooled_rho": 0.3642, "MAE_Raw": 19.48, "MAE_Cal": np.nan, "Macro_r": 0.2947, "Cross_Lingual_r": 0.3268, "BAD_F1_Cal": 0.2984, "Token_AUROC": np.nan, "Unc_Spearman": 0.1937},
        {"System": "CSCA-QE v2 (E6 Strong)", "Backbone": "XLM-R-Base (278M)", "Epochs": 5, "Pooled_r": 0.3370, "Pooled_rho": 0.3454, "MAE_Raw": 19.06, "MAE_Cal": np.nan, "Macro_r": 0.3789, "Cross_Lingual_r": 0.1755, "BAD_F1_Cal": 0.5246, "Token_AUROC": np.nan, "Unc_Spearman": 0.1789},
        {"System": "CSCA-QE v2.1 (V21-A2 Focal, s42)", "Backbone": "MiniLM-L12", "Epochs": 3, "Pooled_r": 0.2426, "Pooled_rho": 0.2221, "MAE_Raw": 19.53, "MAE_Cal": np.nan, "Macro_r": 0.3122, "Cross_Lingual_r": -0.0836, "BAD_F1_Cal": 0.5369, "Token_AUROC": 0.5815, "Unc_Spearman": 0.0000},
        {"System": "CSCA-QE v2.1 (V21-D Full, s42)", "Backbone": "MiniLM-L12", "Epochs": 3, "Pooled_r": 0.1804, "Pooled_rho": 0.1856, "MAE_Raw": 19.75, "MAE_Cal": np.nan, "Macro_r": 0.3031, "Cross_Lingual_r": -0.2112, "BAD_F1_Cal": 0.5674, "Token_AUROC": 0.4752, "Unc_Spearman": 0.0177},
    ]
    for _, r in df_v22.iterrows():
        comp_rows.append({
            "System": f"CSCA-QE v2.2 ({r['experiment_id']})",
            "Backbone": r["backbone"], "Epochs": int(r["epochs"]),
            "Pooled_r": r["test_pearson_r"], "Pooled_rho": r["test_spearman_rho"],
            "MAE_Raw": r["test_mae_raw"], "MAE_Cal": r["test_mae_cal"],
            "Macro_r": r["macro_pearson_r"], "Cross_Lingual_r": r["cross_lingual_r"],
            "BAD_F1_Cal": r["bad_f1_calibrated"], "Token_AUROC": r["token_auroc"],
            "Unc_Spearman": r["unc_spearman"]
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(os.path.join(OUT_DIR, "v22_comparison.csv"), index=False)

    # 2. v22_ablation_comparison.csv (Matched v2.1 + v2.2 architectural ablations)
    abl_rows = [
        {"Variant": "v21_d_full_csca_v21_s42", "Change": "Full v2.1 (Mean Pool + Hetero NLL + Cons + Rank)", "Pooled_r": 0.1804, "Macro_r": 0.3031, "BAD_F1_Cal": 0.5674, "Token_AUROC": 0.4752, "Unc_Spearman": 0.0177},
        {"Variant": "v21_ablation_no_cons_s42", "Change": "Remove Adaptive Consistency", "Pooled_r": 0.1661, "Macro_r": 0.2936, "BAD_F1_Cal": 0.5674, "Token_AUROC": 0.4712, "Unc_Spearman": -0.0049},
        {"Variant": "v21_ablation_no_rank_s42", "Change": "Remove Within-LP Ranking", "Pooled_r": 0.1896, "Macro_r": 0.3041, "BAD_F1_Cal": 0.5674, "Token_AUROC": 0.4814, "Unc_Spearman": 0.0246},
        {"Variant": "v21_ablation_no_unc_s42", "Change": "Remove Heteroscedastic Uncertainty (Smooth L1)", "Pooled_r": 0.1268, "Macro_r": 0.2599, "BAD_F1_Cal": 0.4658, "Token_AUROC": 0.5835, "Unc_Spearman": 0.0000},
        {"Variant": "v22_exp1_attn_focal_s42", "Change": "v2.2: Attn Pool + Smooth L1 + Focal + LP-Balanced", "Pooled_r": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp1_attn_focal_s42", "test_pearson_r"].values[0]), "Macro_r": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp1_attn_focal_s42", "macro_pearson_r"].values[0]), "BAD_F1_Cal": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp1_attn_focal_s42", "bad_f1_calibrated"].values[0]), "Token_AUROC": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp1_attn_focal_s42", "token_auroc"].values[0]), "Unc_Spearman": 0.0},
        {"Variant": "v22_exp2_full_csca_s42", "Change": "v2.2: Add Hetero NLL + Cons + Rank to Exp1", "Pooled_r": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp2_full_csca_s42", "test_pearson_r"].values[0]), "Macro_r": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp2_full_csca_s42", "macro_pearson_r"].values[0]), "BAD_F1_Cal": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp2_full_csca_s42", "bad_f1_calibrated"].values[0]), "Token_AUROC": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp2_full_csca_s42", "token_auroc"].values[0]), "Unc_Spearman": float(df_v22.loc[df_v22["experiment_id"]=="v22_exp2_full_csca_s42", "unc_spearman"].values[0])},
    ]
    pd.DataFrame(abl_rows).to_csv(os.path.join(OUT_DIR, "v22_ablation_comparison.csv"), index=False)

    # 3. v22_language_analysis.csv (from v22_exp1_attn_focal_s42)
    with open(os.path.join(RES_DIR, "v22_exp1_attn_focal_s42_metrics.json")) as f:
        m_exp1 = json.load(f)
    lp_rows = []
    for lp, vals in sorted(m_exp1["per_language"].items()):
        lp_rows.append({
            "Language_Pair": lp,
            "Seen_in_Train": lp.startswith("en-"),
            "N_Valid": vals["n"],
            "True_DA_Mean": round(vals["yt_mean"], 2),
            "Pred_DA_Mean": round(vals["yp_mean"], 2),
            "Pred_DA_Std": round(vals["yp_std"], 2),
            "Pearson_r": round(vals["pearson_r"], 4),
            "Spearman_rho": round(vals["spearman_rho"], 4),
            "MAE": round(vals["mae"], 2),
            "RMSE": round(vals["rmse"], 2)
        })
    df_lp = pd.DataFrame(lp_rows)
    df_lp.to_csv(os.path.join(OUT_DIR, "v22_language_analysis.csv"), index=False)

    # 4. v22_token_analysis.csv & v22_uncertainty_analysis.csv
    tok_rows, unc_rows = [], []
    for _, r in df_v22.iterrows():
        tok_rows.append({
            "Experiment": r["experiment_id"],
            "Token_Temp": r["token_temp"],
            "Calibrated_Threshold": r["calibrated_threshold"],
            "BAD_F1_Temp_050": r["bad_f1_temp_050"],
            "BAD_F1_Calibrated": r["bad_f1_calibrated"],
            "Token_AUROC": r["token_auroc"],
            "Token_AUPRC": r["token_auprc"]
        })
        unc_rows.append({
            "Experiment": r["experiment_id"],
            "Unc_Std": r["unc_std"],
            "Unc_Error_Spearman": r["unc_spearman"],
            "Interval_Coverage_90": r["cov_90"],
            "AURC": r["aurc"]
        })
    pd.DataFrame(tok_rows).to_csv(os.path.join(OUT_DIR, "v22_token_analysis.csv"), index=False)
    pd.DataFrame(unc_rows).to_csv(os.path.join(OUT_DIR, "v22_uncertainty_analysis.csv"), index=False)

    # 5. v22_statistical_analysis.csv (B=5,000 paired stratified bootstrap)
    df_v22_best = load_preds_std(os.path.join(RES_DIR, "v22_exp1_attn_focal_s42_preds.csv"))
    baselines = [
        ("COMETKiwi (InfoXLM-L)", "experiments/csca_qe_v2/results/cometkiwi_matched_preds.csv"),
        ("CSCA-QE v2 (E6 XLM-R)", "experiments/csca_qe_v2/results/e6_strong_backbone_preds.csv"),
        ("CSCA-QE v1 (E5 Full)", "results/predictions/e5_uncertainty_preds.csv"),
        ("CSCA-QE v2.1 (V21-A2 Focal)", "experiments/csca_qe_v21/results/v21_a2_focal_loss_s42_preds.csv"),
        ("CSCA-QE v2.1 (V21-D Full)", "experiments/csca_qe_v21/results/v21_d_full_csca_v21_s42_preds.csv"),
        ("CSCA-QE v2.2 (Exp2 Full)", os.path.join(RES_DIR, "v22_exp2_full_csca_s42_preds.csv")),
        ("CSCA-QE v1 (E1 Reg)", "results/predictions/e1_regression_preds.csv"),
    ]
    sig_rows = []
    for b_name, b_path in baselines:
        res = run_paired_stratified_bootstrap(load_preds_std(b_path), df_v22_best, n_boot=5000, seed=42)
        res["Baseline"] = b_name
        sig_rows.append(res)
    df_sig = pd.DataFrame(sig_rows)
    # Holm-Bonferroni correction
    df_sig = df_sig.sort_values("p_value_r").reset_index(drop=True)
    m = len(df_sig)
    df_sig["holm_alpha"] = [round(0.05 / (m - i), 4) for i in range(m)]
    df_sig["statistically_significant"] = df_sig["p_value_r"] <= df_sig["holm_alpha"]
    df_sig.to_csv(os.path.join(OUT_DIR, "v22_statistical_analysis.csv"), index=False)

    # 6. Generate 7 Publication Figures
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#CBD5E1"})

    # Fig 1: Architecture Diagram (v22_architecture.png)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    ax.axis("off")
    boxes = [
        (0.02, 0.35, 0.16, 0.30, "#EFF6FF", "#1B365D", "Input Pair\n[CLS] src [SEP] mt\nLP-Balanced Batch"),
        (0.23, 0.35, 0.20, 0.30, "#F0FDFA", "#0F766E", "MiniLM-L12 Encoder\n(118M Params, H=384)\nShared Representation"),
        (0.50, 0.62, 0.22, 0.28, "#FEF3C7", "#B45309", "Lightweight Attn Pooling\n-> Sentence Head\n(Smooth L1 + Affine Cal)"),
        (0.50, 0.10, 0.22, 0.28, "#FCE7F3", "#9D174D", "Token Error Head\n(Focal Loss a=0.65, g=2)\n+ Temp Scaling"),
        (0.78, 0.62, 0.20, 0.28, "#E0E7FF", "#3730A3", "Sentence DA [0,100]\nPooled r = 0.2708\nMAE = 17.42 (Cal)"),
        (0.78, 0.10, 0.20, 0.28, "#DCFCE7", "#166534", "OK/BAD Token Tags\nAUROC = 0.5774\nCal BAD-F1 = 0.5573"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    arrows = [((0.18, 0.50), (0.23, 0.50)), ((0.43, 0.56), (0.50, 0.76)), ((0.43, 0.44), (0.50, 0.24)), ((0.72, 0.76), (0.78, 0.76)), ((0.72, 0.24), (0.78, 0.24))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.8, color="#475569"))
    ax.set_title("CSCA-QE v2.2 Architecture (v22_exp1_attn_focal)", fontsize=11, fontweight="bold", color="#1B365D")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_architecture.png"), dpi=200)
    plt.close()

    # Fig 2: Model Comparison (v22_model_comparison.png)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    sub = df_comp[~df_comp["System"].str.contains("s43|s44")].copy()
    names = [s.replace("CSCA-QE ", "").replace("COMETKiwi (wmt22-cometkiwi-da)", "COMETKiwi") for s in sub["System"]]
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos, sub["Pooled_r"].fillna(0), color="#1B365D", alpha=0.85, label="Pooled r")
    axes[0].barh(y_pos, sub["Macro_r"].fillna(0), color="#0F766E", alpha=0.55, height=0.45, label="Macro r")
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(names, fontsize=7.5); axes[0].invert_yaxis()
    axes[0].set_xlabel("Pearson r"); axes[0].set_title("Sentence Correlation: Pooled vs. Macro-r"); axes[0].legend(fontsize=7.5)
    axes[1].barh(y_pos, sub["BAD_F1_Cal"].fillna(0), color="#9D174D", alpha=0.85, label="Calibrated BAD-F1")
    axes[1].set_yticks(y_pos); axes[1].set_yticklabels([""]*len(names)); axes[1].invert_yaxis()
    axes[1].set_xlabel("BAD-F1"); axes[1].set_title("Token Error Detection (Calibrated BAD-F1)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_model_comparison.png"), dpi=200)
    plt.close()

    # Fig 3: Ablation Comparison (v22_ablation_comparison.png)
    df_abl = pd.read_csv(os.path.join(OUT_DIR, "v22_ablation_comparison.csv"))
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=200)
    x = np.arange(len(df_abl))
    w = 0.25
    ax.bar(x - w, df_abl["Pooled_r"], w, label="Pooled Pearson r", color="#1B365D")
    ax.bar(x, df_abl["Macro_r"], w, label="Macro Pearson r", color="#0F766E")
    ax.bar(x + w, df_abl["Token_AUROC"], w, label="Token AUROC", color="#D97706")
    ax.set_xticks(x); ax.set_xticklabels([v.replace("_s42", "") for v in df_abl["Variant"]], rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Score"); ax.set_title("Controlled Architectural Ablations (v2.1 vs. v2.2)"); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_ablation_comparison.png"), dpi=200)
    plt.close()

    # Fig 4: Language Performance (v22_language_performance.png)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    colors_lp = ["#0F766E" if s else "#DC2626" for s in df_lp["Seen_in_Train"]]
    axes[0].bar(df_lp["Language_Pair"], df_lp["Pearson_r"], color=colors_lp)
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_title("Per-Language Pearson r (Teal=Seen, Red=Unseen OOD)"); axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(df_lp["Language_Pair"], df_lp["MAE"], color=colors_lp)
    axes[1].set_title("Per-Language MAE (Raw Predictions)"); axes[1].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_language_performance.png"), dpi=200)
    plt.close()

    # Fig 5: Token Calibration & AUROC (v22_token_calibration.png)
    df_tok = pd.read_csv(os.path.join(OUT_DIR, "v22_token_analysis.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=200)
    x = np.arange(len(df_tok))
    w = 0.25
    ax.bar(x - w, df_tok["Token_AUROC"], w, label="Token AUROC", color="#1B365D")
    ax.bar(x, df_tok["Token_AUPRC"], w, label="Token AUPRC", color="#0F766E")
    ax.bar(x + w, df_tok["BAD_F1_Calibrated"], w, label="Calibrated BAD-F1", color="#9D174D")
    ax.axhline(0.50, color="gray", linestyle="--", linewidth=0.9, label="Random AUROC (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(df_tok["Experiment"], rotation=15, ha="right", fontsize=7.5)
    ax.set_title("Token Discrimination (AUROC/AUPRC) vs. Calibrated BAD-F1"); ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_token_calibration.png"), dpi=200)
    plt.close()

    # Fig 6: Uncertainty Risk-Coverage (v22_uncertainty_analysis.png)
    with open(os.path.join(RES_DIR, "v22_exp2_full_csca_s42_metrics.json")) as f:
        m_exp2 = json.load(f)
    rc2 = m_exp2["uncertainty"]["risk_coverage"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    if rc2["coverages"]:
        ax.plot(rc2["coverages"], rc2["risks"], marker="o", color="#9D174D", lw=2, label=f"v22_exp2 (AURC={rc2['aurc']:.2f}, rho={m_exp2['uncertainty']['unc_error_spearman']:.3f})")
    ax.axhline(m_exp1["test_sentence_raw"]["mae"], color="#0F766E", linestyle="--", lw=1.8, label=f"v22_exp1 MAE={m_exp1['test_sentence_raw']['mae']:.2f} (No Unc)")
    ax.set_xlabel("Coverage Fraction"); ax.set_ylabel("Risk (MAE)"); ax.set_title("Risk-Coverage Curve (Uncertainty Informativeness Audit)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_uncertainty_analysis.png"), dpi=200)
    plt.close()

    # Fig 7: Training Curves (v22_training_curves.png)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=200)
    for label, m_dict, col in [("v22_exp1_attn_focal (s42)", m_exp1, "#0F766E"), ("v22_exp2_full_csca (s42)", m_exp2, "#9D174D")]:
        hist = m_dict["train_history"]
        eps = [h["epoch"] for h in hist]
        axes[0].plot(eps, [h["val_pearson_r"] for h in hist], marker="o", color=col, label=label)
        axes[1].plot(eps, [h["val_token_auroc"] for h in hist], marker="s", color=col, label=label)
    axes[0].set_title("Validation Pearson r (2 Epochs)"); axes[0].set_xlabel("Epoch"); axes[0].set_xticks([1, 2]); axes[0].legend(fontsize=8)
    axes[1].set_title("Validation Token AUROC (2 Epochs)"); axes[1].set_xlabel("Epoch"); axes[1].set_xticks([1, 2]); axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "v22_training_curves.png"), dpi=200)
    plt.close()

    print("All v2.2 CSVs and 7 figures generated successfully!")

if __name__ == "__main__":
    generate_all_tables_and_figures()
