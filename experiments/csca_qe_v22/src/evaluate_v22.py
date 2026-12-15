"""
Comprehensive Evaluation Suite for CSCA-QE v2.2.

Includes:
- Pooled & Macro-within-language Pearson/Spearman, MAE, RMSE, Cross-Lingual r
- Validation-only Affine Score Calibration (a * y_pred + b)
- Validation-only Token Temperature Scaling (T > 0) + Threshold Calibration (tau* in [0.25, 0.70])
- Token Precision, Recall, BAD-F1, Macro-F1, AUROC, AUPRC, Confusion Matrix
- Uncertainty Calibration: Mean/Std/Min/Max, Uncertainty-Error Spearman, AURC, 90% Interval Coverage
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats, optimize
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

def compute_sentence_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 2 or np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "mae": 999.0, "rmse": 999.0, "n": int(len(yt))}
    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return {
        "pearson_r": float(r),
        "spearman_rho": float(rho),
        "mae": mae,
        "rmse": rmse,
        "n": int(len(yt))
    }

def fit_affine_calibration(y_true: np.ndarray, y_pred: np.ndarray):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 5 or np.std(yp) < 1e-9:
        return 1.0, 0.0
    slope, intercept, _, _, _ = stats.linregress(yp, yt)
    return float(slope), float(intercept)

def fit_token_temperature(logits_list: list, labels_list: list) -> float:
    if len(logits_list) == 0:
        return 1.0
    logits_t = torch.tensor(np.array(logits_list), dtype=torch.float32)
    labels_t = torch.tensor(np.array(labels_list), dtype=torch.long)
    def nll(temp):
        if temp <= 0.05:
            return 1e6
        return float(F.cross_entropy(logits_t / temp, labels_t).item())
    res = optimize.minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0

def compute_token_metrics_at_threshold(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5):
    yp = (y_probs >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, yp, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_true, yp, labels=[0, 1]).tolist()
    try:
        auroc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        auroc = 0.5
    try:
        auprc = float(average_precision_score(y_true, y_probs))
    except Exception:
        auprc = float(np.mean(y_true))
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

def find_optimal_token_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    best_f1 = -1.0
    best_th = 0.50
    for th in np.arange(0.25, 0.72, 0.02):
        res = compute_token_metrics_at_threshold(y_true, y_probs, threshold=th)
        if res["bad_f1"] > best_f1:
            best_f1 = res["bad_f1"]
            best_th = float(th)
    return best_th

def compute_risk_coverage(y_true: np.ndarray, y_pred: np.ndarray, y_unc: np.ndarray):
    valid = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(y_unc))
    yt, yp, yu = y_true[valid], y_pred[valid], y_unc[valid]
    if len(yt) < 10:
        return {"aurc": 0.0, "coverages": [], "risks": []}
    sort_idx = np.argsort(yu)
    coverages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    risks = []
    n = len(sort_idx)
    for cov in coverages:
        k = max(1, int(n * cov))
        risks.append(float(np.mean(np.abs(yt[sort_idx[:k]] - yp[sort_idx[:k]]))))
    try:
        aurc = float(np.trapezoid(risks, coverages))
    except AttributeError:
        aurc = float(np.trapz(risks, coverages))
    return {"aurc": aurc, "coverages": coverages, "risks": risks}

def collect_predictions(model, dataloader, device):
    model.eval()
    all_uids, all_lps, all_da_true, all_da_pred, all_da_unc = [], [], [], [], []
    all_token_true, all_token_logits = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_labels = batch["token_labels"].to(device)

            outputs = model(input_ids, attention_mask, return_loss=False)
            scores = outputs["score"].cpu().numpy()
            log_vars = outputs.get("log_var")
            if log_vars is not None:
                # Scale std to DA [0, 100] space
                unc = (torch.sqrt(torch.exp(log_vars.clamp(-5.0, 5.0))) * 100.0).cpu().numpy()
            else:
                unc = np.zeros_like(scores)

            tok_logits = outputs["token_logits"].cpu().numpy()
            tok_targets = token_labels.cpu().numpy()

            all_uids.extend(batch["uid"])
            all_lps.extend(batch["language_pair"])
            all_da_true.extend(batch["da_mean"].numpy())
            all_da_pred.extend(scores)
            all_da_unc.extend(unc)

            for i in range(len(tok_targets)):
                mask = tok_targets[i] >= 0
                if mask.sum() > 0:
                    all_token_true.append(tok_targets[i][mask])
                    all_token_logits.append(tok_logits[i][mask])

    tok_true = np.concatenate(all_token_true) if all_token_true else np.array([], dtype=int)
    tok_logits = np.concatenate(all_token_logits, axis=0) if all_token_logits else np.zeros((0, 2))
    return {
        "uid": all_uids,
        "language_pair": all_lps,
        "da_true": np.array(all_da_true, dtype=float),
        "da_pred": np.array(all_da_pred, dtype=float),
        "da_unc": np.array(all_da_unc, dtype=float),
        "token_true": tok_true,
        "token_logits": tok_logits
    }

def evaluate_predictions(preds_dict: dict, affine_params: tuple = None, token_temp: float = None, token_th: float = None):
    da_true = preds_dict["da_true"]
    da_pred = preds_dict["da_pred"]
    da_unc = preds_dict["da_unc"]
    lps = preds_dict["language_pair"]
    uids = preds_dict["uid"]

    # Sentence metrics (raw)
    sent_raw = compute_sentence_metrics(da_true, da_pred)

    # Affine calibration
    if affine_params is None:
        a, b = fit_affine_calibration(da_true, da_pred)
    else:
        a, b = affine_params
    da_pred_cal = np.clip(a * da_pred + b, 0.0, 100.0)
    sent_cal = compute_sentence_metrics(da_true, da_pred_cal)

    # Token calibration (temperature + threshold)
    tok_true = preds_dict["token_true"]
    tok_logits = preds_dict["token_logits"]
    if len(tok_true) > 0:
        if token_temp is None:
            token_temp = fit_token_temperature(tok_logits, tok_true)
        probs_raw = torch.softmax(torch.tensor(tok_logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
        probs_temp = torch.softmax(torch.tensor(tok_logits / token_temp, dtype=torch.float32), dim=-1)[:, 1].numpy()
        if token_th is None:
            token_th = find_optimal_token_threshold(tok_true, probs_temp)
        tok_default = compute_token_metrics_at_threshold(tok_true, probs_temp, threshold=0.50)
        tok_cal = compute_token_metrics_at_threshold(tok_true, probs_temp, threshold=token_th)
        tok_raw_050 = compute_token_metrics_at_threshold(tok_true, probs_raw, threshold=0.50)
    else:
        token_temp = 1.0
        token_th = 0.50
        tok_default = tok_cal = tok_raw_050 = {}

    # Per-language & macro
    df_eval = pd.DataFrame({
        "uid": uids, "language_pair": lps,
        "da_true": da_true, "da_pred": da_pred,
        "da_pred_cal": da_pred_cal, "da_unc": da_unc
    })
    valid_df = df_eval.dropna(subset=["da_true", "da_pred"])
    per_lp = {}
    lp_r, lp_rho = [], []
    for lp, grp in valid_df.groupby("language_pair"):
        m = compute_sentence_metrics(grp["da_true"].values, grp["da_pred"].values)
        m["yt_mean"] = float(grp["da_true"].mean())
        m["yp_mean"] = float(grp["da_pred"].mean())
        m["yp_std"] = float(grp["da_pred"].std())
        per_lp[lp] = m
        lp_r.append(m["pearson_r"])
        lp_rho.append(m["spearman_rho"])

    macro_r = float(np.mean(lp_r)) if lp_r else 0.0
    macro_rho = float(np.mean(lp_rho)) if lp_rho else 0.0

    lp_means = valid_df.groupby("language_pair").agg({"da_true": "mean", "da_pred": "mean"})
    if len(lp_means) > 1 and lp_means["da_true"].std() > 1e-9 and lp_means["da_pred"].std() > 1e-9:
        cross_r = float(stats.pearsonr(lp_means["da_true"], lp_means["da_pred"])[0])
    else:
        cross_r = 0.0

    # Uncertainty diagnostics
    valid_u = ~(np.isnan(da_true) | np.isnan(da_pred) | np.isnan(da_unc))
    err = np.abs(da_true[valid_u] - da_pred[valid_u])
    u_vals = da_unc[valid_u]
    if len(u_vals) > 1 and np.std(u_vals) > 1e-9:
        unc_spearman = float(stats.spearmanr(u_vals, err)[0])
        cov_90 = float(np.mean(err <= 1.645 * u_vals))
    else:
        unc_spearman = 0.0
        cov_90 = 0.0

    rc = compute_risk_coverage(da_true, da_pred, da_unc)
    unc_stats = {
        "unc_mean": float(np.mean(u_vals)) if len(u_vals) else 0.0,
        "unc_std": float(np.std(u_vals)) if len(u_vals) else 0.0,
        "unc_min": float(np.min(u_vals)) if len(u_vals) else 0.0,
        "unc_max": float(np.max(u_vals)) if len(u_vals) else 0.0,
        "unc_error_spearman": unc_spearman,
        "interval_coverage_90": cov_90,
        "aurc": rc["aurc"],
        "risk_coverage": rc
    }

    return {
        "sentence": sent_raw,
        "sentence_calibrated": sent_cal,
        "affine_params": [a, b],
        "token_temperature": float(token_temp),
        "optimal_threshold": float(token_th),
        "token_raw_050": tok_raw_050,
        "token_temp_050": tok_default,
        "token_temp_calibrated": tok_cal,
        "per_language": per_lp,
        "macro_pearson_r": macro_r,
        "macro_spearman_rho": macro_rho,
        "cross_lingual_pearson_r": cross_r,
        "uncertainty": unc_stats,
        "predictions_df": df_eval
    }
