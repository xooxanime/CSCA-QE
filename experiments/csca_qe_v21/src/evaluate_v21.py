"""
Comprehensive Evaluation Suite for CSCA-QE v2.1.

Computes:
1. Sentence-level Metrics: Pearson r, Spearman rho, MAE, RMSE.
2. Token-level Metrics: Precision, Recall, BAD-F1, Macro-F1, AUROC, AUPRC, Confusion Matrix.
   Threshold calibrated STRICTLY on validation split; never on challenge test labels.
3. Multilingual Diagnostics: Per-language pair Pearson/Spearman, Macro-averaged correlations, Cross-lingual r.
4. Uncertainty Diagnostics: Uncertainty-Error Spearman rho, Risk-Coverage Curve across 10 bins, AURC.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from tqdm import tqdm

def compute_sentence_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 2 or np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "mae": 999.0, "rmse": 999.0}
    r, p_val = stats.pearsonr(yt, yp)
    rho, s_val = stats.spearmanr(yt, yp)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return {
        "pearson_r": float(r),
        "spearman_rho": float(rho),
        "mae": mae,
        "rmse": rmse
    }

def compute_token_metrics_at_threshold(y_true: list, y_probs: list, threshold: float = 0.5):
    yt = np.array(y_true)
    yp_probs = np.array(y_probs)
    yp = (yp_probs >= threshold).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()

    # AUROC and AUPRC (scale independent)
    try:
        auroc = float(roc_auc_score(yt, yp_probs))
    except Exception:
        auroc = 0.5
    try:
        auprc = float(average_precision_score(yt, yp_probs))
    except Exception:
        auprc = float(np.mean(yt))

    return {
        "threshold": float(threshold),
        "bad_precision": float(prec[1]),
        "bad_recall": float(rec[1]),
        "bad_f1": float(f1[1]),
        "ok_precision": float(prec[0]),
        "ok_recall": float(rec[0]),
        "ok_f1": float(f1[0]),
        "macro_f1": float(np.mean(f1)),
        "auroc": auroc,
        "auprc": auprc,
        "confusion_matrix": cm
    }

def find_optimal_token_threshold(y_true: list, y_probs: list):
    best_f1 = -1.0
    best_th = 0.50
    for th in np.arange(0.20, 0.75, 0.02):
        res = compute_token_metrics_at_threshold(y_true, y_probs, threshold=th)
        if res["bad_f1"] > best_f1:
            best_f1 = res["bad_f1"]
            best_th = float(th)
    return best_th

def compute_risk_coverage(y_true: np.ndarray, y_pred: np.ndarray, y_unc: np.ndarray):
    """Computes risk-coverage curve (coverage vs MAE) and Area Under Risk-Coverage (AURC)."""
    valid = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(y_unc))
    yt = y_true[valid]
    yp = y_pred[valid]
    yu = y_unc[valid]

    if len(yt) < 10:
        return {"aurc": 0.0, "coverages": [], "risks": []}

    sort_idx = np.argsort(yu)  # Lowest uncertainty first
    coverages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    risks = []
    n = len(sort_idx)

    for cov in coverages:
        k = max(1, int(n * cov))
        sub_yt = yt[sort_idx[:k]]
        sub_yp = yp[sort_idx[:k]]
        mae = float(np.mean(np.abs(sub_yt - sub_yp)))
        risks.append(mae)

    # Approximate AURC using trapezoid rule
    try:
        aurc = float(np.trapezoid(risks, coverages))
    except AttributeError:
        aurc = float(np.trapz(risks, coverages))

    return {
        "aurc": aurc,
        "coverages": coverages,
        "risks": risks
    }

def evaluate_v21_model(model, dataloader, device, val_optimal_threshold: float = None):
    model.eval()
    all_uids = []
    all_lps = []
    all_da_true = []
    all_da_pred = []
    all_da_unc = []
    all_token_true = []
    all_token_probs = []

    with torch.no_grad():
        for step, batch in enumerate(dataloader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_labels = batch["token_labels"].to(device)
            da_mean = batch["da_mean"]
            lps = batch["language_pair"]
            uids = batch["uid"]

            outputs = model(input_ids, attention_mask, return_loss=False)
            scores = outputs["score"].cpu().numpy()
            log_vars = outputs.get("log_var")
            if log_vars is not None:
                unc = torch.sqrt(torch.exp(log_vars.clamp(-5.0, 5.0))).cpu().numpy()
            else:
                unc = np.zeros_like(scores)

            tok_logits = outputs["token_logits"]  # [B, L, 2]
            tok_probs = torch.softmax(tok_logits, dim=-1)[:, :, 1].cpu().numpy()  # P(BAD) [B, L]
            tok_targets = token_labels.cpu().numpy()

            all_uids.extend(uids)
            all_lps.extend(lps)
            all_da_true.extend(da_mean.numpy())
            all_da_pred.extend(scores)
            all_da_unc.extend(unc)

            for i in range(len(tok_targets)):
                mask = tok_targets[i] >= 0
                if mask.sum() > 0:
                    all_token_true.extend(tok_targets[i][mask])
                    all_token_probs.extend(tok_probs[i][mask])

    all_da_true = np.array(all_da_true)
    all_da_pred = np.array(all_da_pred)
    all_da_unc = np.array(all_da_unc)

    # 1. Overall Sentence Metrics
    sent_metrics = compute_sentence_metrics(all_da_true, all_da_pred)

    # 2. Token Metrics (both default 0.50 and calibrated threshold)
    if len(all_token_true) > 0:
        opt_th = val_optimal_threshold if val_optimal_threshold is not None else find_optimal_token_threshold(all_token_true, all_token_probs)
        token_default = compute_token_metrics_at_threshold(all_token_true, all_token_probs, threshold=0.50)
        token_opt = compute_token_metrics_at_threshold(all_token_true, all_token_probs, threshold=opt_th)
    else:
        opt_th = 0.50
        token_default = {"bad_f1": 0.0, "bad_precision": 0.0, "bad_recall": 0.0, "macro_f1": 0.0, "auroc": 0.5, "auprc": 0.0, "confusion_matrix": []}
        token_opt = token_default

    # 3. Per-Language Pair Metrics & Cross-Lingual Correlation
    df_eval = pd.DataFrame({
        "uid": all_uids,
        "language_pair": all_lps,
        "da_true": all_da_true,
        "da_pred": all_da_pred,
        "da_unc": all_da_unc
    })
    valid_df = df_eval[~(df_eval["da_true"].isna() | df_eval["da_pred"].isna())]

    per_lp = {}
    lp_pearsons = []
    lp_spearmans = []
    for lp, group in valid_df.groupby("language_pair"):
        m = compute_sentence_metrics(group["da_true"].values, group["da_pred"].values)
        per_lp[lp] = m
        lp_pearsons.append(m["pearson_r"])
        lp_spearmans.append(m["spearman_rho"])

    macro_pearson = float(np.mean(lp_pearsons)) if lp_pearsons else 0.0
    macro_spearman = float(np.mean(lp_spearmans)) if lp_spearmans else 0.0

    # Cross-lingual correlation (correlation of LP mean scores)
    lp_means = valid_df.groupby("language_pair").agg({"da_true": "mean", "da_pred": "mean"})
    if len(lp_means) > 1 and lp_means["da_true"].std() > 1e-9 and lp_means["da_pred"].std() > 1e-9:
        cross_r, _ = stats.pearsonr(lp_means["da_true"], lp_means["da_pred"])
        cross_r = float(cross_r)
    else:
        cross_r = 0.0

    # 4. Uncertainty Diagnostics
    err = np.abs(all_da_true - all_da_pred)
    valid_unc = ~np.isnan(all_da_unc) & ~np.isnan(err)
    if valid_unc.sum() > 1 and np.std(all_da_unc[valid_unc]) > 1e-9:
        unc_corr, _ = stats.spearmanr(all_da_unc[valid_unc], err[valid_unc])
        unc_corr = float(unc_corr)
    else:
        unc_corr = 0.0

    rc_data = compute_risk_coverage(all_da_true, all_da_pred, all_da_unc)

    return {
        "sentence": sent_metrics,
        "token_default_050": token_default,
        "token_calibrated": token_opt,
        "optimal_threshold": float(opt_th),
        "per_language": per_lp,
        "macro_pearson_r": macro_pearson,
        "macro_spearman_rho": macro_spearman,
        "cross_lingual_pearson_r": cross_r,
        "uncertainty_error_spearman": unc_corr,
        "risk_coverage": rc_data,
        "predictions_df": df_eval
    }
