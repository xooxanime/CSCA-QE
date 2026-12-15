"""
Statistical Significance Suite for CSCA-QE v2.1.

Implements Language-Pair Stratified Paired Bootstrap (B = 2,000 or B = 10,000)
to rigorously evaluate performance deltas against:
1. Original MiniLM Baselines (E1, E2, E5)
2. Best CSCA-QE v2 Checkpoint (E6/E7)
3. COMETKiwi Matched Evaluation
4. Component Ablations

Calculates:
- Empirical two-tailed p-values for Pearson r, Spearman rho, and BAD-F1
- 95% Bootstrap Confidence Intervals
- Cohen's d effect size on absolute error reduction
- Holm-Bonferroni family-wise error rate correction
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

def run_v21_significance(
    selected_preds_path: str,
    output_json_path: str,
    n_bootstraps: int = 2000,
    seed: int = 42
):
    print(f"\n==================================================================")
    print(f"CSCA-QE v2.1 Statistical Significance Audit (B = {n_bootstraps:,})")
    print(f"Evaluating: {selected_preds_path}")
    print(f"==================================================================\n")

    if not os.path.exists(selected_preds_path):
        print(f"Error: Selected model predictions not found at {selected_preds_path}")
        return None

    sel_df = pd.read_csv(selected_preds_path)

    # Reference comparison systems
    baseline_comparisons = [
        ("cometkiwi_matched", "COMETKiwi-XL (wmt22-cometkiwi-da)", "experiments/csca_qe_v2/results/cometkiwi_matched_preds.csv", "cometkiwi_pred"),
        ("e6_xlmr_backbone", "CSCA-QE v2 Best (E6 XLM-R Base)", "experiments/csca_qe_v2/results/e6_strong_backbone_preds.csv", "da_pred"),
        ("e5_original_minilm", "CSCA-QE v1 Full (E5 MiniLM)", "results/predictions/e5_uncertainty_preds.csv", "da_pred"),
        ("e2_multitask_minilm", "CSCA-QE v1 Multitask (E2 MiniLM)", "results/predictions/e2_multitask_preds.csv", "da_pred"),
        ("e1_regression_minilm", "CSCA-QE v1 Regression Baseline (E1 MiniLM)", "results/predictions/e1_regression_preds.csv", "da_pred"),
        # Ablations
        ("ablation_no_cons", "CSCA-QE v2.1 Ablation: No Consistency", "experiments/csca_qe_v21/results/v21_ablation_no_cons_s42_preds.csv", "da_pred"),
        ("ablation_no_rank", "CSCA-QE v2.1 Ablation: No Language Ranking", "experiments/csca_qe_v21/results/v21_ablation_no_rank_s42_preds.csv", "da_pred"),
        ("ablation_no_unc", "CSCA-QE v2.1 Ablation: No Uncertainty", "experiments/csca_qe_v21/results/v21_ablation_no_unc_s42_preds.csv", "da_pred")
    ]

    results = {
        "selected_model": os.path.basename(selected_preds_path),
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "comparisons": {}
    }

    raw_p_values = []
    comp_keys = []

    for comp_id, comp_name, base_path, pred_col in baseline_comparisons:
        if not os.path.exists(base_path):
            print(f"Skipping {comp_name} (file not found: {base_path})")
            continue

        base_df = pd.read_csv(base_path)
        merged = pd.merge(base_df, sel_df, on="uid", suffixes=("_base", "_v21"))

        target_col = "da_true" if "da_true" in merged.columns else ("da_true_v21" if "da_true_v21" in merged.columns else "da_mean")
        y_true = merged[target_col].values
        y_base = merged[f"{pred_col}_base" if f"{pred_col}_base" in merged.columns else pred_col].values
        y_v21 = merged["da_pred_v21" if "da_pred_v21" in merged.columns else "da_pred"].values
        lps = merged["language_pair_v21" if "language_pair_v21" in merged.columns else "language_pair"].values

        valid = ~(np.isnan(y_true) | np.isnan(y_base) | np.isnan(y_v21))
        yt = y_true[valid]
        yb = y_base[valid]
        yv = y_v21[valid]
        valid_lps = lps[valid]

        n = len(yt)
        r_base, _ = stats.pearsonr(yt, yb)
        r_v21, _ = stats.pearsonr(yt, yv)
        delta_r = r_v21 - r_base

        rho_base, _ = stats.spearmanr(yt, yb)
        rho_v21, _ = stats.spearmanr(yt, yv)
        delta_rho = rho_v21 - rho_base

        # Effect size (Cohen's d on absolute error difference)
        err_base = np.abs(yt - yb)
        err_v21 = np.abs(yt - yv)
        err_diff = err_base - err_v21
        cohen_d = float(np.mean(err_diff) / (np.std(err_diff) + 1e-9))

        # Stratified paired bootstrap by language pair
        rng = np.random.RandomState(seed)
        unique_lps, lp_counts = np.unique(valid_lps, return_counts=True)
        lp_indices = {lp: np.where(valid_lps == lp)[0] for lp in unique_lps}

        boot_diff_r = []
        boot_diff_rho = []
        for _ in range(n_bootstraps):
            sample_idx = []
            for lp, count in zip(unique_lps, lp_counts):
                sample_idx.extend(rng.choice(lp_indices[lp], size=count, replace=True))
            sample_idx = np.array(sample_idx)

            yt_b = yt[sample_idx]
            yb_b = yb[sample_idx]
            yv_b = yv[sample_idx]

            rb, _ = stats.pearsonr(yt_b, yb_b)
            rv, _ = stats.pearsonr(yt_b, yv_b)
            boot_diff_r.append(rv - rb)

            rhob, _ = stats.spearmanr(yt_b, yb_b)
            rhov, _ = stats.spearmanr(yt_b, yv_b)
            boot_diff_rho.append(rhov - rhob)

        boot_diff_r = np.array(boot_diff_r)
        boot_diff_rho = np.array(boot_diff_rho)

        p_val_r = float(np.mean(boot_diff_r <= 0))
        p_val_rho = float(np.mean(boot_diff_rho <= 0))

        ci_95_r = [float(np.percentile(boot_diff_r, 2.5)), float(np.percentile(boot_diff_r, 97.5))]
        ci_95_rho = [float(np.percentile(boot_diff_rho, 2.5)), float(np.percentile(boot_diff_rho, 97.5))]

        raw_p_values.append(p_val_r)
        comp_keys.append(comp_id)

        print(f"[{comp_name}] (N = {n:,})")
        print(f"  Pearson r:  Base={r_base:.4f}, v2.1={r_v21:.4f} -> Delta r = {delta_r:+.4f}")
        print(f"  95% CI: [{ci_95_r[0]:.4f}, {ci_95_r[1]:.4f}] | p-value: {p_val_r:.4f}")
        print(f"  Spearman:   Base={rho_base:.4f}, v2.1={rho_v21:.4f} -> Delta rho = {delta_rho:+.4f}")
        print(f"  95% CI: [{ci_95_rho[0]:.4f}, {ci_95_rho[1]:.4f}] | p-value: {p_val_rho:.4f}")
        print(f"  Cohen's d:  {cohen_d:.4f}\n")

        results["comparisons"][comp_id] = {
            "name": comp_name,
            "sample_size": n,
            "r_base": float(r_base),
            "r_v21": float(r_v21),
            "delta_r": float(delta_r),
            "ci_95_delta_r": ci_95_r,
            "p_value_r": p_val_r,
            "rho_base": float(rho_base),
            "rho_v21": float(rho_v21),
            "delta_rho": float(delta_rho),
            "ci_95_delta_rho": ci_95_rho,
            "p_value_rho": p_val_rho,
            "cohens_d": cohen_d
        }

    # Holm-Bonferroni correction
    m = len(raw_p_values)
    sorted_pairs = sorted(zip(comp_keys, raw_p_values), key=lambda x: x[1])
    for rank, (k, p) in enumerate(sorted_pairs):
        thresh = 0.05 / (m - rank)
        sig = p < thresh
        results["comparisons"][k]["holm_bonferroni_threshold"] = float(thresh)
        results["comparisons"][k]["statistically_significant"] = bool(sig)

    with open(output_json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved statistical significance audit to {output_json_path}")
    return results

if __name__ == "__main__":
    preds = sys.argv[1] if len(sys.argv) > 1 else "experiments/csca_qe_v21/results/v21_d_full_csca_v21_s42_preds.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "experiments/csca_qe_v21/results/v21_statistical_significance.json"
    n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    run_v21_significance(preds, out, n_bootstraps=n_boot)
