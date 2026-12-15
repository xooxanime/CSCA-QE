"""Generate publication-quality figures, tables, and comparative analyses."""
import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

RESULTS_DIR = "results"
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PREDS_DIR = os.path.join(RESULTS_DIR, "predictions")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def compile_all_results():
    """Compiles all metrics from results/metrics/*.json into structured summary and tables."""
    print("Compiling all experiment metrics...")
    
    # Load published baselines from research/baseline_comparison.csv
    baseline_csv = os.path.join("research", "baseline_comparison.csv")
    pub_baselines = pd.read_csv(baseline_csv) if os.path.exists(baseline_csv) else pd.DataFrame()

    records = []
    # Add published baselines
    for _, row in pub_baselines.iterrows():
        records.append({
            "model": row["system"],
            "type": row["model_type"],
            "supervision": row["supervision"],
            "pearson_r": float(row["pearson_r"]),
            "spearman_rho": float(row["spearman_rho"]),
            "cross_lingual_r": float(row["cross_lingual_r"]),
            "bad_f1": 0.0,
            "macro_f1": 0.0,
            "source": "Published (IndicQE-APE Paper Table 8)"
        })

    # Read our experiment runs
    exp_files = glob.glob(os.path.join(METRICS_DIR, "*.json"))
    exp_results = {}
    for f in sorted(exp_files):
        exp_id = os.path.basename(f).replace("_metrics.json", "")
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        exp_results[exp_id] = data

        sent = data["overall_sentence"]
        tok = data.get("overall_token", {})
        records.append({
            "model": exp_id,
            "type": "CSCA-QE Architecture" if "e" in exp_id else "Metric",
            "supervision": "Supervised (Trained)",
            "pearson_r": round(sent["pearson_r"], 4),
            "spearman_rho": round(sent["spearman_rho"], 4),
            "cross_lingual_r": round(sent.get("cross_lingual_r", 0.0), 4),
            "bad_f1": round(tok.get("f1_bad", 0.0), 4),
            "macro_f1": round(tok.get("macro_f1", 0.0), 4),
            "mae": round(sent.get("mae", 0.0), 4),
            "rmse": round(sent.get("rmse", 0.0), 4),
            "source": "Experimental Reproduction"
        })

    df_comp = pd.DataFrame(records)
    df_comp.to_csv(os.path.join(RESULTS_DIR, "final_comparison.csv"), index=False)
    print(f"Saved results/final_comparison.csv ({len(df_comp)} models)")

    # Language-wise breakdown table
    lang_records = []
    for exp_id, data in exp_results.items():
        per_lang = data.get("per_language", {})
        for lp, m in per_lang.items():
            lang_records.append({
                "model": exp_id,
                "language_pair": lp,
                "pearson_r": round(m["pearson_r"], 4),
                "spearman_rho": round(m["spearman_rho"], 4),
                "mae": round(m.get("mae", 0.0), 4)
            })
    df_lang = pd.DataFrame(lang_records)
    df_lang.to_csv(os.path.join(RESULTS_DIR, "language_wise_results.csv"), index=False)
    print("Saved results/language_wise_results.csv")

    # Ablation table
    ablation_records = []
    ablation_order = ["e1_regression", "e2_multitask", "e3_consistency", "e4_ranking", "e5_uncertainty"]
    for eid in ablation_order:
        if eid in exp_results:
            d = exp_results[eid]
            s = d["overall_sentence"]
            t = d.get("overall_token", {})
            u = d.get("uncertainty", {})
            ablation_records.append({
                "experiment": eid,
                "description": {
                    "e1_regression": "Regression Head Only",
                    "e2_multitask": "+ Token Error Detection Head",
                    "e3_consistency": "+ Cross-Signal Consistency Loss",
                    "e4_ranking": "+ Language-Balanced Margin Ranking",
                    "e5_uncertainty": "+ Heteroscedastic Uncertainty Calibration"
                }.get(eid, eid),
                "pearson_r": round(s["pearson_r"], 4),
                "spearman_rho": round(s["spearman_rho"], 4),
                "cross_lingual_r": round(s.get("cross_lingual_r", 0.0), 4),
                "bad_f1": round(t.get("f1_bad", 0.0), 4),
                "macro_f1": round(t.get("macro_f1", 0.0), 4),
                "aurc": round(u.get("aurc", 0.0), 4)
            })
    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv(os.path.join(RESULTS_DIR, "ablation_results.csv"), index=False)
    print("Saved results/ablation_results.csv")

    summary_json = {
        "benchmark": "IndicQE-APE",
        "total_experiments_evaluated": len(exp_results),
        "ablation_summary": ablation_records,
        "best_model": ablation_records[-1] if ablation_records else {}
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary_json, fp, indent=2)

    # Generate all plots
    generate_all_figures(df_comp, df_lang, df_abl, exp_results)

def generate_all_figures(df_comp, df_lang, df_abl, exp_results):
    print("Generating publication-quality figures...")
    
    # 1. Overall Baseline Comparison Barplot
    plt.figure(figsize=(12, 6))
    plot_df = df_comp.sort_values(by="pearson_r", ascending=True)
    colors = ['#1f77b4' if 'Published' in s else '#ff7f0e' for s in plot_df["source"]]
    ax = plt.barh(plot_df["model"], plot_df["pearson_r"], color=colors)
    plt.title("IndicQE-APE Challenge Test: Overall Pearson Correlation (r)", fontsize=14, fontweight="bold")
    plt.xlabel("Pearson Correlation (r)", fontsize=12)
    plt.xlim(-0.05, 0.80)
    for p in ax:
        width = p.get_width()
        plt.text(width + 0.01, p.get_y() + p.get_height()/2, f"{width:.3f}", va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "overall_baseline_comparison.png"), dpi=300)
    plt.close()

    # 2. Pearson Correlation by Language Pair
    if not df_lang.empty:
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_lang, x="language_pair", y="pearson_r", hue="model", palette="Set2")
        plt.title("Sentence-Level Pearson Correlation Across Indic Language Pairs", fontsize=14, fontweight="bold")
        plt.xlabel("Language Pair", fontsize=12)
        plt.ylabel("Pearson Correlation (r)", fontsize=12)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "pearson_by_language_pair.png"), dpi=300)
        plt.close()

    # 3. Spearman Correlation by Language Pair
    if not df_lang.empty:
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_lang, x="language_pair", y="spearman_rho", hue="model", palette="Paired")
        plt.title("Sentence-Level Spearman Correlation Across Indic Language Pairs", fontsize=14, fontweight="bold")
        plt.xlabel("Language Pair", fontsize=12)
        plt.ylabel("Spearman Correlation (ρ)", fontsize=12)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "spearman_by_language_pair.png"), dpi=300)
        plt.close()

    # 4. Token-Level Error Detection Macro-F1 & BAD-F1
    if not df_abl.empty and "bad_f1" in df_abl.columns:
        plt.figure(figsize=(9, 5))
        x = np.arange(len(df_abl))
        width = 0.35
        plt.bar(x - width/2, df_abl["bad_f1"], width, label='BAD-class F1', color='#d62728')
        plt.bar(x + width/2, df_abl["macro_f1"], width, label='Macro F1', color='#2ca02c')
        plt.xticks(x, df_abl["experiment"], rotation=20)
        plt.title("Token-Level Error Detection Performance Across Ablations", fontsize=14, fontweight="bold")
        plt.ylabel("F1 Score", fontsize=12)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "token_f1_comparison.png"), dpi=300)
        plt.close()

    # 5. Ablation Progression (Pearson, Cross-Lingual r, Spearman)
    if not df_abl.empty:
        plt.figure(figsize=(10, 5))
        plt.plot(df_abl["experiment"], df_abl["pearson_r"], marker='o', linewidth=2, label="Pearson r (within)", color='navy')
        plt.plot(df_abl["experiment"], df_abl["spearman_rho"], marker='s', linewidth=2, label="Spearman ρ", color='teal')
        plt.plot(df_abl["experiment"], df_abl["cross_lingual_r"], marker='^', linewidth=2, linestyle='--', label="Cross-Lingual r", color='crimson')
        plt.title("CSCA-QE Component Ablation Trajectory", fontsize=14, fontweight="bold")
        plt.xlabel("Experimental Configuration", fontsize=12)
        plt.ylabel("Correlation Coefficient", fontsize=12)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "ablation_trajectory.png"), dpi=300)
        plt.close()

    # 6. Quality Prediction vs Human Score Scatter (Best Model)
    best_preds_file = glob.glob(os.path.join(PREDS_DIR, "*preds.csv"))
    if best_preds_file:
        best_pred_path = best_preds_file[-1]
        df_p = pd.read_csv(best_pred_path)
        valid = df_p[df_p["da_true"].notna() & df_p["da_pred"].notna()]
        sample_pts = valid.sample(n=min(1500, len(valid)), random_state=42)

        plt.figure(figsize=(7, 7))
        sns.regplot(data=sample_pts, x="da_true", y="da_pred", scatter_kws={'alpha': 0.3, 'color': 'indigo'}, line_kws={'color': 'red'})
        plt.title("Model Quality Prediction vs Human Direct Assessment Score", fontsize=14, fontweight="bold")
        plt.xlabel("Human Direct Assessment (DA) Score", fontsize=12)
        plt.ylabel("CSCA-QE Predicted Score", fontsize=12)
        plt.xlim(0, 100)
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "prediction_vs_human_scatter.png"), dpi=300)
        plt.close()

        # 7. Error Distribution (|y_true - y_pred|)
        plt.figure(figsize=(9, 5))
        errors = np.abs(valid["da_true"] - valid["da_pred"])
        sns.histplot(errors, bins=40, kde=True, color="purple")
        plt.title("Prediction Absolute Error Distribution (|DA_true - DA_pred|)", fontsize=14, fontweight="bold")
        plt.xlabel("Absolute Error", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "error_distribution.png"), dpi=300)
        plt.close()

        # 8. Confusion Matrix for Token Error Detection
        for exp_id, data in exp_results.items():
            tok_cm = data.get("overall_token", {}).get("confusion_matrix")
            if tok_cm and len(tok_cm) == 2:
                plt.figure(figsize=(6, 5))
                sns.heatmap(tok_cm, annot=True, fmt='d', cmap="Blues", xticklabels=["Pred OK", "Pred BAD"], yticklabels=["True OK", "True BAD"])
                plt.title(f"Token Error Confusion Matrix ({exp_id})", fontsize=12, fontweight="bold")
                plt.tight_layout()
                plt.savefig(os.path.join(FIG_DIR, f"confusion_matrix_{exp_id}.png"), dpi=300)
                plt.close()

        # 9. Calibration & Risk-Coverage Curve
        # Prefer e5_uncertainty or any model with non-zero uncertainty correlation
        target_exp = "e5_uncertainty" if "e5_uncertainty" in exp_results else list(exp_results.keys())[0]
        unc_data = exp_results[target_exp].get("uncertainty", {})
        covs = unc_data.get("coverages")
        risks = unc_data.get("risks")
        if covs and risks and not any(np.isnan(r) for r in risks):
            plt.figure(figsize=(8, 5))
            plt.plot(covs, risks, marker='o', color='darkorange', linewidth=2)
            plt.title(f"Risk-Coverage Curve ({target_exp}) [AURC = {unc_data.get('aurc', 0.0):.3f}]", fontsize=14, fontweight="bold")
            plt.xlabel("Coverage (Fraction of Evaluated Hypotheses)", fontsize=12)
            plt.ylabel("Selective Risk (Mean Absolute Error)", fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, "risk_coverage_curve.png"), dpi=300)
            plt.close()

    print("All publication figures successfully created in results/figures/")

if __name__ == "__main__":
    compile_all_results()

