"""
Evaluate official COMETKiwi checkpoint on the exact 2,500 challenge test set.
"""
import os
import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parent.parent.parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import json
import torch
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm
from src.test_cometkiwi_evaluator import COMETKiwiEvaluator

def run_cometkiwi_evaluation():
    print("--- Evaluating Official COMETKiwi (wmt22-cometkiwi-da) on Challenge Test (N=2,500) ---")
    ckpt_path = os.path.expanduser("~/.cache/huggingface/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/1ad785194e391eebc6c53e2d0776cada8f83179a/checkpoints/model.ckpt")
    evaluator = COMETKiwiEvaluator(ckpt_path)
    evaluator.eval()

    # Load the exact 2500 samples used in E1-E5
    ref_preds = pd.read_csv("results/predictions/e1_regression_preds.csv")
    test_uids = set(ref_preds["uid"].tolist())

    df_challenge = pd.read_parquet("data/processed/challenge.parquet")
    df_test = df_challenge[df_challenge["uid"].isin(test_uids)].copy()
    
    # Sort to match ref_preds order
    df_test = df_test.set_index("uid").loc[ref_preds["uid"]].reset_index()
    print(f"Loaded {len(df_test)} matched test samples.")

    batch_size = 16
    all_scores = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(df_test), batch_size), desc="COMETKiwi Inference"):
            batch = df_test.iloc[i:i + batch_size]
            mts = [str(x) for x in batch["mt"].tolist()]
            srcs = [str(x) for x in batch["source"].tolist()]
            scores = evaluator(mts, srcs).cpu().numpy()
            all_scores.extend(scores.tolist())

    df_test["cometkiwi_pred"] = all_scores
    
    # Compute metrics against human da_mean
    mask = ~(df_test["da_mean"].isna() | df_test["cometkiwi_pred"].isna())
    yt = df_test.loc[mask, "da_mean"].values
    yp = df_test.loc[mask, "cometkiwi_pred"].values

    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    mae = float(np.mean(np.abs(yt - yp * 100.0))) if yp.max() <= 1.5 else float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - (yp * 100.0 if yp.max() <= 1.5 else yp)) ** 2)))

    # Cross-lingual r
    lp_stats = df_test[mask].groupby("language_pair").agg({"da_mean": "mean", "cometkiwi_pred": "mean"})
    cross_r, _ = stats.pearsonr(lp_stats["da_mean"], lp_stats["cometkiwi_pred"])

    results = {
        "system": "COMETKiwi (wmt22-cometkiwi-da Official Checkpoint)",
        "test_sample_size": len(yt),
        "pearson_r": float(r),
        "spearman_rho": float(rho),
        "mae": float(mae),
        "rmse": float(rmse),
        "cross_lingual_pearson_r": float(cross_r),
        "per_language_pearson": {}
    }

    for lp, grp in df_test[mask].groupby("language_pair"):
        if len(grp) > 5 and grp["da_mean"].std() > 1e-9:
            lp_r, _ = stats.pearsonr(grp["da_mean"], grp["cometkiwi_pred"])
            results["per_language_pearson"][lp] = float(lp_r)

    print("\n--- COMETKiwi Evaluation Results on Matched 2,500 Test Slice ---")
    print(f"  Pearson r:       {results['pearson_r']:.4f}")
    print(f"  Spearman rho:    {results['spearman_rho']:.4f}")
    print(f"  Cross-Lingual r: {results['cross_lingual_pearson_r']:.4f}")
    for lp, lpr in results["per_language_pearson"].items():
        print(f"    {lp}: r = {lpr:.4f}")

    os.makedirs("experiments/csca_qe_v2/results", exist_ok=True)
    with open("experiments/csca_qe_v2/results/cometkiwi_matched_eval.json", "w") as f:
        json.dump(results, f, indent=2)

    df_test[["uid", "language_pair", "da_mean", "cometkiwi_pred"]].to_csv(
        "experiments/csca_qe_v2/results/cometkiwi_matched_preds.csv", index=False
    )
    print("Saved COMETKiwi matched evaluation results.")

if __name__ == "__main__":
    run_cometkiwi_evaluation()
