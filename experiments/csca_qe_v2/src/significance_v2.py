"""
Statistical Significance Suite for CSCA-QE v2 using B = 10,000 Paired Bootstrap.

Evaluates:
- E10 vs COMETKiwi (Matched test slice)
- E10 vs E6 (Strong backbone baseline)
- E10 vs E5 (Original MiniLM CSCA-QE)
- E10 vs Ablations (quantifying isolated component significance)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

def run_v2_significance_audit(n_bootstraps: int = 10000, seed: int = 42):
    print(f"\n==================================================================")
    print(f"CSCA-QE v2 Statistical Significance Audit (B = {n_bootstraps:,} Bootstraps)")
    print(f"==================================================================\n")

    res_dir = "experiments/csca_qe_v2/results"
    e10_preds_path = os.path.join(res_dir, "e10_uncertainty_task_fusion_preds.csv")
    if not os.path.exists(e10_preds_path):
        print(f"E10 predictions not found at {e10_preds_path}. Cannot run significance test yet.")
        return

    e10_df = pd.read_csv(e10_preds_path)

    # Baselines and comparisons
    comparisons = [
        ("cometkiwi_matched", "Official COMETKiwi Checkpoint", os.path.join(res_dir, "cometkiwi_matched_preds.csv"), "cometkiwi_pred"),
        ("e6_strong_backbone", "E6 (Strong Backbone)", os.path.join(res_dir, "e6_strong_backbone_preds.csv"), "da_pred"),
        ("e5_original_minilm", "E5 (Original MiniLM CSCA-QE)", "results/predictions/e5_uncertainty_preds.csv", "da_pred"),
        ("ablation_no_adaptive_consistency", "Ablation: No Adaptive Consistency", os.path.join(res_dir, "ablation_no_adaptive_consistency_preds.csv"), "da_pred"),
        ("ablation_no_improved_ranking", "Ablation: No Improved Ranking", os.path.join(res_dir, "ablation_no_improved_ranking_preds.csv"), "da_pred"),
        ("ablation_no_pcgrad", "Ablation: No PCGrad", os.path.join(res_dir, "ablation_no_pcgrad_preds.csv"), "da_pred")
    ]

    significance_results = {
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "comparisons": {}
    }

    raw_p_values = []
    comp_keys = []

    for comp_id, comp_name, file_path, pred_col in comparisons:
        if not os.path.exists(file_path):
            print(f"Skipping {comp_name} (file not found: {file_path})")
            continue

        base_df = pd.read_csv(file_path)
        # Match by uid
        merged = pd.merge(base_df, e10_df, on="uid", suffixes=("_base", "_e10"))
        
        target_col = "da_true" if "da_true" in merged.columns else ("da_true_e10" if "da_true_e10" in merged.columns else "da_mean")
        y_true = merged[target_col].values
        y_base = merged[f"{pred_col}_base" if f"{pred_col}_base" in merged.columns else pred_col].values
        y_e10 = merged["da_pred_e10" if "da_pred_e10" in merged.columns else "da_pred"].values
        lps = merged["language_pair_e10" if "language_pair_e10" in merged.columns else "language_pair"].values

        valid = ~(np.isnan(y_true) | np.isnan(y_base) | np.isnan(y_e10))
        yt = y_true[valid]
        yb = y_base[valid]
        ye = y_e10[valid]
        lps = lps[valid]

        n = len(yt)
        r_base, _ = stats.pearsonr(yt, yb)
        r_e10, _ = stats.pearsonr(yt, ye)
        delta_r = r_e10 - r_base

        rho_base, _ = stats.spearmanr(yt, yb)
        rho_e10, _ = stats.spearmanr(yt, ye)
        delta_rho = rho_e10 - rho_base

        # Cohen's d on absolute error reduction
        err_diff = np.abs(yt - yb) - np.abs(yt - ye)
        cohen_d = float(np.mean(err_diff) / (np.std(err_diff) + 1e-9))

        # Stratified paired bootstrap
        rng = np.random.RandomState(seed)
        unique_lps, lp_counts = np.unique(lps, return_counts=True)
        lp_indices = {lp: np.where(lps == lp)[0] for lp in unique_lps}

        boot_diff_r = []
        boot_diff_rho = []
        for _ in range(n_bootstraps):
            sample_idx = []
            for lp, count in zip(unique_lps, lp_counts):
                sample_idx.extend(rng.choice(lp_indices[lp], size=count, replace=True))
            sample_idx = np.array(sample_idx)

            yt_b = yt[sample_idx]
            yb_b = yb[sample_idx]
            ye_b = ye[sample_idx]

            rb, _ = stats.pearsonr(yt_b, yb_b)
            re, _ = stats.pearsonr(yt_b, ye_b)
            boot_diff_r.append(re - rb)

            rhob, _ = stats.spearmanr(yt_b, yb_b)
            rhoe, _ = stats.spearmanr(yt_b, ye_b)
            boot_diff_rho.append(rhoe - rhob)

        boot_diff_r = np.array(boot_diff_r)
        boot_diff_rho = np.array(boot_diff_rho)

        p_val_r = float(np.mean(boot_diff_r <= 0))
        p_val_rho = float(np.mean(boot_diff_rho <= 0))

        ci_95_r = [float(np.percentile(boot_diff_r, 2.5)), float(np.percentile(boot_diff_r, 97.5))]
        ci_95_rho = [float(np.percentile(boot_diff_rho, 2.5)), float(np.percentile(boot_diff_rho, 97.5))]

        raw_p_values.append(p_val_r)
        comp_keys.append(comp_id)

        print(f"\n[E10 vs {comp_name}] (N = {n:,} paired instances)")
        print(f"  Pearson r:  Base={r_base:.4f}, E10={r_e10:.4f} -> Delta r = +{delta_r:.4f}")
        print(f"  95% CI: [{ci_95_r[0]:.4f}, {ci_95_r[1]:.4f}] | Empirical p-value: {p_val_r:.6f}")
        print(f"  Spearman:   Base={rho_base:.4f}, E10={rho_e10:.4f} -> Delta rho = +{delta_rho:.4f}")
        print(f"  95% CI: [{ci_95_rho[0]:.4f}, {ci_95_rho[1]:.4f}] | Empirical p-value: {p_val_rho:.6f}")
        print(f"  Cohen's d:  {cohen_d:.4f}")

        significance_results["comparisons"][comp_id] = {
            "name": comp_name,
            "sample_size": n,
            "r_base": float(r_base),
            "r_e10": float(r_e10),
            "delta_r": float(delta_r),
            "ci_95_delta_r": ci_95_r,
            "empirical_p_value_r": p_val_r,
            "rho_base": float(rho_base),
            "rho_e10": float(rho_e10),
            "delta_rho": float(delta_rho),
            "ci_95_delta_rho": ci_95_rho,
            "empirical_p_value_rho": p_val_rho,
            "cohens_d": cohen_d
        }

    # Holm-Bonferroni correction
    m = len(raw_p_values)
    sorted_pairs = sorted(zip(comp_keys, raw_p_values), key=lambda x: x[1])
    for rank, (k, p) in enumerate(sorted_pairs):
        thresh = 0.05 / (m - rank)
        sig = p < thresh
        significance_results["comparisons"][k]["holm_bonferroni_threshold"] = thresh
        significance_results["comparisons"][k]["statistically_significant"] = sig

    out_path = os.path.join(res_dir, "v2_statistical_significance.json")
    with open(out_path, "w") as f:
        json.dump(significance_results, f, indent=2)
    print(f"\nSaved statistical significance results to {out_path}")

if __name__ == "__main__":
    run_v2_significance_audit(n_bootstraps=10000, seed=42)
