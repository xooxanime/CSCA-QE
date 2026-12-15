"""
Comprehensive statistical significance audit using B = 10,000 paired bootstrap resamples.
Accounts for:
- Exact empirical p-values (resolution 1e-4)
- 95% and 99% bootstrap confidence intervals
- Language-stratified paired bootstrap
- Effect size (Delta r, Delta rho, standardized error Cohen's d)
- Multiple-comparison adjustments (Bonferroni and Holm-Bonferroni)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

def run_statistical_audit(n_bootstraps: int = 10000, seed: int = 42):
    print(f"--- Running Statistical Audit with B = {n_bootstraps:,} Bootstrap Resamples ---")
    preds_dir = os.path.join("results", "predictions")
    
    e5_df = pd.read_csv(os.path.join(preds_dir, "e5_uncertainty_preds.csv"))
    
    comparisons = [
        ("e1_regression", "E1 (Regression Baseline)"),
        ("e2_multitask", "E2 (Multitask Reg+Tok)"),
        ("e3_consistency", "E3 (+Consistency Loss)"),
        ("e4_ranking", "E4 (+Language Ranking)"),
    ]
    
    audit_results = {
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "multiple_testing_correction": {
            "family_wise_error_rate_alpha": 0.05,
            "bonferroni_threshold": 0.05 / len(comparisons),
            "method": "Bonferroni and Holm-Bonferroni step-down"
        },
        "pairwise_comparisons": {}
    }
    
    raw_p_values_r = []
    raw_p_values_rho = []
    comp_keys = []
    
    for base_id, base_name in comparisons:
        base_df = pd.read_csv(os.path.join(preds_dir, f"{base_id}_preds.csv"))
        merged = pd.merge(base_df, e5_df, on=["uid", "language_pair"], suffixes=("_base", "_e5"))
        
        # Valid non-NaN mask
        valid = ~(merged["da_true_e5"].isna() | merged["da_pred_base"].isna() | merged["da_pred_e5"].isna())
        merged = merged[valid].reset_index(drop=True)
        
        yt = merged["da_true_e5"].values
        yb = merged["da_pred_base"].values
        ye5 = merged["da_pred_e5"].values
        lps = merged["language_pair"].values
        
        n = len(yt)
        rng = np.random.RandomState(seed)
        
        # Base observed statistics
        r_base, _ = stats.pearsonr(yt, yb)
        r_e5, _ = stats.pearsonr(yt, ye5)
        obs_delta_r = r_e5 - r_base
        
        rho_base, _ = stats.spearmanr(yt, yb)
        rho_e5, _ = stats.spearmanr(yt, ye5)
        obs_delta_rho = rho_e5 - rho_base
        
        err_base = np.abs(yt - yb)
        err_e5 = np.abs(yt - ye5)
        err_diff = err_base - err_e5 # Positive means E5 has lower error
        cohen_d = float(np.mean(err_diff) / (np.std(err_diff) + 1e-9))
        
        # Paired bootstrap
        boot_diff_r = []
        boot_diff_rho = []
        
        # Stratified language sampling
        unique_lps, lp_counts = np.unique(lps, return_counts=True)
        lp_indices = {lp: np.where(lps == lp)[0] for lp in unique_lps}
        
        for _ in range(n_bootstraps):
            # Stratified resample within language pairs
            sample_idx = []
            for lp, count in zip(unique_lps, lp_counts):
                sample_idx.extend(rng.choice(lp_indices[lp], size=count, replace=True))
            sample_idx = np.array(sample_idx)
            
            yt_b = yt[sample_idx]
            yb_b = yb[sample_idx]
            ye5_b = ye5[sample_idx]
            
            if np.std(yt_b) < 1e-9 or np.std(yb_b) < 1e-9 or np.std(ye5_b) < 1e-9:
                continue
                
            rb, _ = stats.pearsonr(yt_b, yb_b)
            re5, _ = stats.pearsonr(yt_b, ye5_b)
            boot_diff_r.append(re5 - rb)
            
            rhob, _ = stats.spearmanr(yt_b, yb_b)
            rhoe5, _ = stats.spearmanr(yt_b, ye5_b)
            boot_diff_rho.append(rhoe5 - rhob)
            
        boot_diff_r = np.array(boot_diff_r)
        boot_diff_rho = np.array(boot_diff_rho)
        
        # Exact empirical p-values (fraction where E5 <= Base)
        p_val_r = float(np.mean(boot_diff_r <= 0))
        p_val_rho = float(np.mean(boot_diff_rho <= 0))
        
        ci_95_r = [float(np.percentile(boot_diff_r, 2.5)), float(np.percentile(boot_diff_r, 97.5))]
        ci_99_r = [float(np.percentile(boot_diff_r, 0.5)), float(np.percentile(boot_diff_r, 99.5))]
        
        ci_95_rho = [float(np.percentile(boot_diff_rho, 2.5)), float(np.percentile(boot_diff_rho, 97.5))]
        ci_99_rho = [float(np.percentile(boot_diff_rho, 0.5)), float(np.percentile(boot_diff_rho, 99.5))]
        
        raw_p_values_r.append(p_val_r)
        raw_p_values_rho.append(p_val_rho)
        comp_keys.append(base_id)
        
        print(f"\n[E5 vs {base_name}] (N = {n} paired samples)")
        print(f"  Observed r: Base={r_base:.4f}, E5={r_e5:.4f} -> Delta r = +{obs_delta_r:.4f}")
        print(f"  95% CI: [{ci_95_r[0]:.4f}, {ci_95_r[1]:.4f}] | 99% CI: [{ci_99_r[0]:.4f}, {ci_99_r[1]:.4f}]")
        print(f"  Empirical p-value (Pearson): {p_val_r:.6f} {'(< 0.0001)' if p_val_r == 0 else ''}")
        print(f"  Observed rho: Base={rho_base:.4f}, E5={rho_e5:.4f} -> Delta rho = +{obs_delta_rho:.4f}")
        print(f"  95% CI: [{ci_95_rho[0]:.4f}, {ci_95_rho[1]:.4f}] | 99% CI: [{ci_99_rho[0]:.4f}, {ci_99_rho[1]:.4f}]")
        print(f"  Empirical p-value (Spearman): {p_val_rho:.6f} {'(< 0.0001)' if p_val_rho == 0 else ''}")
        print(f"  Effect Size (Error Reduction Cohen's d): {cohen_d:.4f}")
        
        audit_results["pairwise_comparisons"][base_id] = {
            "baseline": base_name,
            "sample_size": n,
            "observed_r_base": float(r_base),
            "observed_r_e5": float(r_e5),
            "delta_r": float(obs_delta_r),
            "ci_95_delta_r": ci_95_r,
            "ci_99_delta_r": ci_99_r,
            "empirical_p_value_r": p_val_r,
            "observed_rho_base": float(rho_base),
            "observed_rho_e5": float(rho_e5),
            "delta_rho": float(obs_delta_rho),
            "ci_95_delta_rho": ci_95_rho,
            "ci_99_delta_rho": ci_99_rho,
            "empirical_p_value_rho": p_val_rho,
            "error_reduction_cohens_d": cohen_d
        }
        
    # Apply Holm-Bonferroni corrections
    print("\n--- Multiple-Comparison Correction (Holm-Bonferroni) ---")
    m = len(comparisons)
    sorted_pairs = sorted(zip(comp_keys, raw_p_values_r), key=lambda x: x[1])
    for rank, (k, p) in enumerate(sorted_pairs):
        thresh = 0.05 / (m - rank)
        sig = p < thresh
        audit_results["pairwise_comparisons"][k]["holm_bonferroni_threshold_r"] = thresh
        audit_results["pairwise_comparisons"][k]["statistically_significant_after_correction"] = sig
        print(f"  Comparison E5 vs {k}: p={p:.6f}, rank={rank+1}, Holm-threshold={thresh:.4f} -> Significant: {sig}")
        
    out_path = os.path.join("research", "statistical_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\n[OK] Saved statistical audit to {out_path}")

if __name__ == "__main__":
    run_statistical_audit(n_bootstraps=10000, seed=42)
