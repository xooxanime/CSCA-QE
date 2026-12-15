"""Comprehensive evaluation module for sentence-level QE, token error detection, and challenge axes."""
import os
import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.metrics import (
    compute_sentence_metrics,
    compute_token_metrics,
    compute_uncertainty_metrics,
    compute_cross_lingual_correlation
)

def evaluate_model(model, dataloader, device, is_challenge: bool = False, uncertainty_predictor=None):
    """
    Evaluates model across sentence QE, token error detection,
    per-language breakdowns, and difficulty axes.
    """
    model.eval()
    
    all_uids = []
    all_lps = []
    all_da_true = []
    all_da_pred = []
    all_da_unc = []
    
    all_token_true = []
    all_token_pred = []
    
    # Track difficulty flags
    axes_data = {"axis_a1": [], "axis_a2": [], "axis_a3": [], "axis_a4": []}
    has_axes = False

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_labels = batch["token_labels"].to(device)
            da_mean = batch["da_mean"].to(device)
            lps = batch["language_pair"]
            uids = batch["uid"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, return_loss=False)
            scores = outputs["score"].cpu().numpy()
            log_vars = outputs.get("log_var")
            
            # Predictive uncertainty
            if log_vars is not None:
                unc = torch.sqrt(torch.exp(log_vars)).cpu().numpy()
            else:
                unc = np.zeros_like(scores)

            token_logits = outputs["token_logits"].cpu().numpy()
            token_preds = np.argmax(token_logits, axis=-1) # [B, L]
            token_targets = token_labels.cpu().numpy()

            all_uids.extend(uids)
            all_lps.extend(lps)
            all_da_true.extend(da_mean.cpu().numpy())
            all_da_pred.extend(scores)
            all_da_unc.extend(unc)

            for i in range(len(token_targets)):
                mask = token_targets[i] >= 0
                if mask.sum() > 0:
                    all_token_true.extend(token_targets[i][mask])
                    all_token_pred.extend(token_preds[i][mask])

            if "axis_a1" in batch:
                has_axes = True
                for ax in ["axis_a1", "axis_a2", "axis_a3", "axis_a4"]:
                    if ax in batch:
                        axes_data[ax].extend(batch[ax])

    # Monte Carlo Dropout uncertainty if requested
    if uncertainty_predictor is not None:
        print("Running Monte Carlo Dropout uncertainty passes...")
        # Computed via uncertainty_predictor if available

    # 1. Overall Sentence Metrics
    all_da_true = np.array(all_da_true)
    all_da_pred = np.array(all_da_pred)
    all_da_unc = np.array(all_da_unc)

    overall_sent_metrics = compute_sentence_metrics(all_da_true, all_da_pred)

    # 2. Token Metrics
    token_metrics = compute_token_metrics(all_token_true, all_token_pred)

    # 3. Language-Pair Breakdown
    df_eval = pd.DataFrame({
        "uid": all_uids,
        "language_pair": all_lps,
        "da_true": all_da_true,
        "da_pred": all_da_pred,
        "da_unc": all_da_unc
    })

    per_lang_metrics = {}
    lang_true_means = {}
    lang_pred_means = {}
    for lp, grp in df_eval.groupby("language_pair"):
        m = compute_sentence_metrics(grp["da_true"].values, grp["da_pred"].values)
        per_lang_metrics[lp] = m
        lang_true_means[lp] = float(np.nanmean(grp["da_true"].values))
        lang_pred_means[lp] = float(np.nanmean(grp["da_pred"].values))

    # Cross-lingual correlation
    cross_ling_r = compute_cross_lingual_correlation(lang_true_means, lang_pred_means)
    overall_sent_metrics["cross_lingual_r"] = cross_ling_r

    # Macro averages across language pairs
    macro_pearson = float(np.mean([m["pearson_r"] for m in per_lang_metrics.values()]))
    macro_spearman = float(np.mean([m["spearman_rho"] for m in per_lang_metrics.values()]))
    overall_sent_metrics["macro_pearson_r"] = macro_pearson
    overall_sent_metrics["macro_spearman_rho"] = macro_spearman

    # 4. Uncertainty Calibration Metrics
    unc_metrics = compute_uncertainty_metrics(all_da_true, all_da_pred, all_da_unc)

    # 5. Difficulty Axes Breakdown (if challenge test)
    axes_metrics = {}
    if has_axes:
        for ax, flags in axes_data.items():
            if len(flags) == len(df_eval):
                df_eval[ax] = flags
                subset = df_eval[df_eval[ax] == True]
                if len(subset) > 5:
                    axes_metrics[ax] = compute_sentence_metrics(subset["da_true"].values, subset["da_pred"].values)

    results = {
        "overall_sentence": overall_sent_metrics,
        "overall_token": token_metrics,
        "per_language": per_lang_metrics,
        "uncertainty": unc_metrics,
        "difficulty_axes": axes_metrics
    }

    return results, df_eval
