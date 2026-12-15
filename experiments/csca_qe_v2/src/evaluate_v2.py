"""
Evaluation module for CSCA-QE v2.
Computes sentence metrics, calibrated token metrics, cross-lingual metrics, and uncertainty.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

def compute_sentence_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 2 or np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "mae": 999.0, "rmse": 999.0}
    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return {"pearson_r": float(r), "spearman_rho": float(rho), "mae": mae, "rmse": rmse}

def compute_token_metrics_at_threshold(y_true: list, y_probs: list, threshold: float = 0.5):
    yt = np.array(y_true)
    yp_probs = np.array(y_probs)
    yp = (yp_probs >= threshold).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1], zero_division=0)
    macro_f1 = float(np.mean(f1))
    bad_f1 = float(f1[1])
    bad_prec = float(prec[1])
    bad_rec = float(rec[1])
    return {
        "threshold": threshold,
        "bad_f1": bad_f1,
        "bad_precision": bad_prec,
        "bad_recall": bad_rec,
        "macro_f1": macro_f1
    }

def find_optimal_token_threshold(y_true: list, y_probs: list):
    best_f1 = -1.0
    best_th = 0.5
    for th in np.arange(0.20, 0.75, 0.02):
        res = compute_token_metrics_at_threshold(y_true, y_probs, threshold=th)
        if res["bad_f1"] > best_f1:
            best_f1 = res["bad_f1"]
            best_th = float(th)
    return best_th

def evaluate_v2_model(model, dataloader, device, val_optimal_threshold: float = None):
    model.eval()
    all_uids = []
    all_lps = []
    all_da_true = []
    all_da_pred = []
    all_da_unc = []
    all_token_true = []
    all_token_probs = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating v2", leave=False):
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

            tok_logits = outputs["token_logits"] # [B, L, 2]
            tok_probs = torch.softmax(tok_logits, dim=-1)[:, :, 1].cpu().numpy() # P(BAD) [B, L]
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

    # 1. Sentence metrics
    sent_metrics = compute_sentence_metrics(all_da_true, all_da_pred)

    # 2. Token metrics
    if len(all_token_true) > 0:
        opt_th = val_optimal_threshold if val_optimal_threshold is not None else find_optimal_token_threshold(all_token_true, all_token_probs)
        token_default = compute_token_metrics_at_threshold(all_token_true, all_token_probs, threshold=0.50)
        token_opt = compute_token_metrics_at_threshold(all_token_true, all_token_probs, threshold=opt_th)
    else:
        opt_th = 0.50
        token_default = {"bad_f1": 0.0, "bad_precision": 0.0, "bad_recall": 0.0, "macro_f1": 0.0}
        token_opt = token_default

    # 3. Cross-lingual correlation
    df_eval = pd.DataFrame({"language_pair": all_lps, "da_true": all_da_true, "da_pred": all_da_pred})
    df_eval = df_eval[~(df_eval["da_true"].isna() | df_eval["da_pred"].isna())]
    lp_stats = df_eval.groupby("language_pair").agg({"da_true": "mean", "da_pred": "mean"})
    if len(lp_stats) > 1 and lp_stats["da_true"].std() > 1e-9 and lp_stats["da_pred"].std() > 1e-9:
        cross_r, _ = stats.pearsonr(lp_stats["da_true"], lp_stats["da_pred"])
        cross_r = float(cross_r)
    else:
        cross_r = 0.0

    # 4. Uncertainty correlation
    err = np.abs(all_da_true - all_da_pred)
    valid_unc = ~np.isnan(all_da_unc) & ~np.isnan(err)
    if valid_unc.sum() > 1 and np.std(all_da_unc[valid_unc]) > 1e-9:
        unc_corr, _ = stats.spearmanr(all_da_unc[valid_unc], err[valid_unc])
        unc_corr = float(unc_corr)
    else:
        unc_corr = 0.0

    return {
        "sentence": sent_metrics,
        "token_default_050": token_default,
        "token_optimal": token_opt,
        "optimal_threshold": opt_th,
        "cross_lingual_pearson_r": cross_r,
        "uncertainty_error_spearman": unc_corr,
        "predictions_df": pd.DataFrame({
            "uid": all_uids,
            "language_pair": all_lps,
            "da_true": all_da_true,
            "da_pred": all_da_pred,
            "da_unc": all_da_unc
        })
    }
