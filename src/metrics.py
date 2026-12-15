"""Evaluation metrics for sentence-level QE, token-level error detection, and uncertainty calibration."""
import numpy as np
import scipy.stats as stats
from sklearn.metrics import precision_recall_fscore_support, mean_absolute_error, mean_squared_error, confusion_matrix

def compute_sentence_metrics(y_true, y_pred):
    """
    Compute sentence-level quality estimation metrics.
    Handles potential edge cases (e.g. zero variance).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Filter any NaNs
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    if len(y_true) < 2:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "kendall_tau": 0.0, "mae": 0.0, "rmse": 0.0}

    # Pearson r
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    if std_true < 1e-9 or std_pred < 1e-9:
        pearson_r, p_val = 0.0, 1.0
        spearman_rho, sp_val = 0.0, 1.0
        kendall_tau, kt_val = 0.0, 1.0
    else:
        pearson_r, p_val = stats.pearsonr(y_true, y_pred)
        spearman_rho, sp_val = stats.spearmanr(y_true, y_pred)
        kendall_tau, kt_val = stats.kendalltau(y_true, y_pred)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    return {
        "pearson_r": float(pearson_r),
        "pearson_p": float(p_val),
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(sp_val),
        "kendall_tau": float(kendall_tau),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4)
    }

def compute_cross_lingual_correlation(lang_true_means, lang_pred_means):
    """
    Compute Pearson correlation between per-language-pair mean human score
    and per-language-pair mean predicted score.
    """
    trues = list(lang_true_means.values())
    preds = [lang_pred_means[k] for k in lang_true_means.keys()]
    if len(trues) < 3 or np.std(trues) < 1e-9 or np.std(preds) < 1e-9:
        return 0.0
    r, _ = stats.pearsonr(trues, preds)
    return float(r)

def compute_token_metrics(y_true, y_pred):
    """
    Compute token-level error detection metrics (OK=0, BAD=1).
    Ignores -100 labels.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    mask = (y_true >= 0)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {"precision_bad": 0.0, "recall_bad": 0.0, "f1_bad": 0.0, "macro_f1": 0.0}

    # Binary labels: 0 = OK, 1 = BAD
    # BAD class metrics
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    macro_f1 = float(np.mean(f1))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "precision_ok": float(prec[0]),
        "recall_ok": float(rec[0]),
        "f1_ok": float(f1[0]),
        "precision_bad": float(prec[1]),
        "recall_bad": float(rec[1]),
        "f1_bad": float(f1[1]),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm
    }

def compute_uncertainty_metrics(y_true, y_pred, uncertainty_pred):
    """
    Evaluate uncertainty calibration.
    Computes:
    - Correlation between predicted uncertainty (sigma) and absolute prediction error (|y - y_pred|)
    - Risk-coverage curve points and AU-RCC (Area Under Risk-Coverage Curve).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    uncertainty = np.asarray(uncertainty_pred, dtype=np.float64)

    # Filter any NaNs
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(uncertainty))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    uncertainty = uncertainty[valid_mask]

    errors = np.abs(y_true - y_pred)
    
    # Correlation between confidence/uncertainty and actual error
    if np.std(uncertainty) > 1e-9 and np.std(errors) > 1e-9:
        unc_err_corr, _ = stats.spearmanr(uncertainty, errors)
    else:
        unc_err_corr = 0.0

    # Risk-Coverage curve: sort by confidence (ascending uncertainty)
    sorted_indices = np.argsort(uncertainty)
    coverages = np.linspace(0.1, 1.0, 10)
    risks = []
    n = len(sorted_indices)
    for cov in coverages:
        k = max(1, int(cov * n))
        subset_err = errors[sorted_indices[:k]]
        risks.append(float(np.mean(subset_err)))

    aurc = float(np.trapezoid(risks, coverages) if hasattr(np, 'trapezoid') else np.trapz(risks, coverages))

    return {
        "uncertainty_error_spearman": float(unc_err_corr),
        "aurc": round(aurc, 4),
        "coverages": coverages.tolist(),
        "risks": risks
    }

def paired_bootstrap_test(y_true, y_pred_a, y_pred_b, n_bootstraps: int = 1000, seed: int = 42):
    """
    Paired bootstrap hypothesis test for Pearson r and Spearman rho.
    Tests whether Model B is statistically significantly superior to Model A.
    Returns: diff_r, p_value_r, ci_lower_r, ci_upper_r, diff_rho, p_value_rho.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred_a = np.asarray(y_pred_a, dtype=np.float64)
    y_pred_b = np.asarray(y_pred_b, dtype=np.float64)

    # Filter NaNs
    valid = ~(np.isnan(y_true) | np.isnan(y_pred_a) | np.isnan(y_pred_b))
    y_true = y_true[valid]
    y_pred_a = y_pred_a[valid]
    y_pred_b = y_pred_b[valid]

    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs_r = []
    diffs_rho = []

    r_a_base, _ = stats.pearsonr(y_true, y_pred_a)
    r_b_base, _ = stats.pearsonr(y_true, y_pred_b)
    obs_diff_r = r_b_base - r_a_base

    rho_a_base, _ = stats.spearmanr(y_true, y_pred_a)
    rho_b_base, _ = stats.spearmanr(y_true, y_pred_b)
    obs_diff_rho = rho_b_base - rho_a_base

    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        ya_b = y_pred_a[idx]
        yb_b = y_pred_b[idx]

        if np.std(yt_b) < 1e-9 or np.std(ya_b) < 1e-9 or np.std(yb_b) < 1e-9:
            continue

        ra, _ = stats.pearsonr(yt_b, ya_b)
        rb, _ = stats.pearsonr(yt_b, yb_b)
        diffs_r.append(rb - ra)

        rho_a, _ = stats.spearmanr(yt_b, ya_b)
        rho_b, _ = stats.spearmanr(yt_b, yb_b)
        diffs_rho.append(rho_b - rho_a)

    diffs_r = np.array(diffs_r)
    diffs_rho = np.array(diffs_rho)

    # One-sided p-value: fraction of bootstrap replicates where Model B did not outperform Model A
    p_val_r = float(np.mean(diffs_r <= 0))
    p_val_rho = float(np.mean(diffs_rho <= 0))

    ci_low_r, ci_high_r = float(np.percentile(diffs_r, 2.5)), float(np.percentile(diffs_r, 97.5))
    ci_low_rho, ci_high_rho = float(np.percentile(diffs_rho, 2.5)), float(np.percentile(diffs_rho, 97.5))

    return {
        "observed_diff_r": float(obs_diff_r),
        "p_value_r": p_val_r,
        "ci_95_r": [ci_low_r, ci_high_r],
        "observed_diff_rho": float(obs_diff_rho),
        "p_value_rho": p_val_rho,
        "ci_95_rho": [ci_low_rho, ci_high_rho]
    }

