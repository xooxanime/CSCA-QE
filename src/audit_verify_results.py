"""
Independent verification and recomputation of all experimental results.
"""
import os
import sys
import json
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader

from src.utils import set_seed, get_device
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from src.model import CSCAQEModel
from src.metrics import compute_sentence_metrics, compute_token_metrics, compute_uncertainty_metrics

EXPERIMENTS = ["e1_regression", "e2_multitask", "e3_consistency", "e4_ranking", "e5_uncertainty"]

def recompute_from_saved_predictions():
    print("--- 1. Recomputing from saved prediction CSVs ---")
    results = []
    
    for exp in EXPERIMENTS:
        pred_path = os.path.join("results", "predictions", f"{exp}_preds.csv")
        metric_path = os.path.join("results", "metrics", f"{exp}_metrics.json")
        
        df = pd.read_csv(pred_path)
        with open(metric_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
            
        valid = ~(df["da_true"].isna() | df["da_pred"].isna())
        yt = df.loc[valid, "da_true"].values
        yp = df.loc[valid, "da_pred"].values
        yu = df.loc[valid, "da_unc"].values
        
        # Sentence metrics
        r_p, _ = stats.pearsonr(yt, yp)
        r_s, _ = stats.spearmanr(yt, yp)
        r_k, _ = stats.kendalltau(yt, yp)
        mae = mean_absolute_error(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        
        # Cross-lingual r
        lang_t = df.loc[valid].groupby("language_pair")["da_true"].mean()
        lang_p = df.loc[valid].groupby("language_pair")["da_pred"].mean()
        r_cross, _ = stats.pearsonr(lang_t, lang_p)
        
        # Uncertainty
        unc_m = compute_uncertainty_metrics(yt, yp, yu)
        
        saved_sent = saved["overall_sentence"]
        saved_tok = saved.get("overall_token", {})
        saved_unc = saved.get("uncertainty", {})
        
        diff_p = abs(r_p - saved_sent["pearson_r"])
        diff_s = abs(r_s - saved_sent["spearman_rho"])
        diff_cross = abs(r_cross - saved_sent.get("cross_lingual_r", 0.0))
        
        print(f"[{exp}]")
        print(f"  Pearson r:       recomputed={r_p:.5f}, saved={saved_sent['pearson_r']:.5f}, diff={diff_p:.2e}")
        print(f"  Spearman rho:    recomputed={r_s:.5f}, saved={saved_sent['spearman_rho']:.5f}, diff={diff_s:.2e}")
        print(f"  MAE:             recomputed={mae:.4f}, saved={saved_sent['mae']:.4f}")
        print(f"  RMSE:            recomputed={rmse:.4f}, saved={saved_sent['rmse']:.4f}")
        print(f"  Cross-Lingual r: recomputed={r_cross:.5f}, saved={saved_sent.get('cross_lingual_r', 0.0):.5f}, diff={diff_cross:.2e}")
        print(f"  AURC:            recomputed={unc_m['aurc']}, saved={saved_unc.get('aurc')}")
        print(f"  Unc-Error Corr:  recomputed={unc_m['uncertainty_error_spearman']:.4f}, saved={saved_unc.get('uncertainty_error_spearman'):.4f}")
        
        results.append({
            "experiment": exp,
            "recomputed_pearson": r_p,
            "saved_pearson": saved_sent["pearson_r"],
            "diff_pearson": diff_p,
            "recomputed_spearman": r_s,
            "saved_spearman": saved_sent["spearman_rho"],
            "diff_spearman": diff_s,
            "recomputed_cross_lingual_r": r_cross,
            "saved_cross_lingual_r": saved_sent.get("cross_lingual_r", 0.0),
            "recomputed_mae": mae,
            "saved_mae": saved_sent["mae"],
            "recomputed_rmse": rmse,
            "saved_rmse": saved_sent["rmse"],
            "saved_bad_f1": saved_tok.get("f1_bad", 0.0),
            "saved_macro_f1": saved_tok.get("macro_f1", 0.0),
            "recomputed_aurc": unc_m["aurc"],
            "saved_aurc": saved_unc.get("aurc", 0.0)
        })
        
    return results

def recompute_token_metrics_from_checkpoints():
    print("\n--- 2. Recomputing Token Metrics directly from Model Checkpoints ---")
    device = get_device()
    tokenizer = QETokenizer(max_length=96)
    
    # Load exact challenge test slice
    test_df = pd.read_parquet(os.path.join("data", "processed", "challenge.parquet"))
    seed = 42
    test_eval_size = 2500
    if test_eval_size < len(test_df):
        test_df_sample = test_df.sample(n=test_eval_size, random_state=seed).reset_index(drop=True)
    else:
        test_df_sample = test_df
        
    test_dataset = QEDataset(test_df_sample, tokenizer, is_train=False)
    collator = QECollator(pad_token_id=tokenizer.tokenizer.pad_token_id or 1)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collator)
    
    token_results = {}
    
    for exp in EXPERIMENTS:
        ckpt_path = os.path.join("checkpoints", exp, "best_model.pt")
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found for {exp}: {ckpt_path}")
            continue
            
        predict_variance = (exp == "e5_uncertainty")
        model = CSCAQEModel(
            predict_variance=predict_variance
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        
        all_token_true = []
        all_token_pred = []
        all_token_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_labels = batch["token_labels"].to(device)
                
                out = model(input_ids=input_ids, attention_mask=attention_mask, return_loss=False)
                logits = out["token_logits"].cpu().numpy()
                probs = torch.softmax(out["token_logits"], dim=-1)[:, :, 1].cpu().numpy() # P(BAD)
                preds = np.argmax(logits, axis=-1)
                targets = token_labels.cpu().numpy()
                
                for i in range(len(targets)):
                    mask = targets[i] >= 0
                    if mask.sum() > 0:
                        all_token_true.extend(targets[i][mask])
                        all_token_pred.extend(preds[i][mask])
                        all_token_probs.extend(probs[i][mask])
                        
        all_token_true = np.array(all_token_true)
        all_token_pred = np.array(all_token_pred)
        all_token_probs = np.array(all_token_probs)
        
        tok_m = compute_token_metrics(all_token_true, all_token_pred)
        
        # Also compute BAD frequency and prediction rate
        total_toks = len(all_token_true)
        true_bad_count = int(np.sum(all_token_true == 1))
        pred_bad_count = int(np.sum(all_token_pred == 1))
        
        print(f"[{exp}] Token Evaluation:")
        print(f"  Total Valid Evaluated Subwords: {total_toks}")
        print(f"  True BAD: {true_bad_count} ({true_bad_count/total_toks*100:.2f}%), Pred BAD: {pred_bad_count} ({pred_bad_count/total_toks*100:.2f}%)")
        print(f"  Precision BAD: {tok_m['precision_bad']:.4f}")
        print(f"  Recall BAD:    {tok_m['recall_bad']:.4f}")
        print(f"  F1 BAD:        {tok_m['f1_bad']:.4f}")
        print(f"  Precision OK:  {tok_m['precision_ok']:.4f}")
        print(f"  Recall OK:     {tok_m['recall_ok']:.4f}")
        print(f"  F1 OK:         {tok_m['f1_ok']:.4f}")
        print(f"  Macro-F1:      {tok_m['macro_f1']:.4f}")
        print(f"  Confusion Matrix: {tok_m['confusion_matrix']}")
        
        # Also check mean predicted P(BAD) across true classes
        mean_p_bad_for_true_bad = float(np.mean(all_token_probs[all_token_true == 1]))
        mean_p_bad_for_true_ok = float(np.mean(all_token_probs[all_token_true == 0]))
        print(f"  Mean P(BAD) | True BAD: {mean_p_bad_for_true_bad:.4f}")
        print(f"  Mean P(BAD) | True OK:  {mean_p_bad_for_true_ok:.4f}")
        
        token_results[exp] = {
            "metrics": tok_m,
            "true_bad_rate": true_bad_count / total_toks,
            "pred_bad_rate": pred_bad_count / total_toks,
            "mean_p_bad_true_bad": mean_p_bad_for_true_bad,
            "mean_p_bad_true_ok": mean_p_bad_for_true_ok,
            "all_token_probs": all_token_probs,
            "all_token_true": all_token_true
        }
        
    return token_results

if __name__ == "__main__":
    sent_res = recompute_from_saved_predictions()
    tok_res = recompute_token_metrics_from_checkpoints()
    
    # Merge and save to research/metric_recomputation.csv
    recomp_rows = []
    for r in sent_res:
        exp = r["experiment"]
        t = tok_res.get(exp, {}).get("metrics", {})
        recomp_rows.append({
            "experiment": exp,
            "saved_pearson_r": r["saved_pearson"],
            "audit_pearson_r": r["recomputed_pearson"],
            "diff_pearson_r": r["diff_pearson"],
            "saved_spearman_rho": r["saved_spearman"],
            "audit_spearman_rho": r["recomputed_spearman"],
            "diff_spearman_rho": r["diff_spearman"],
            "saved_cross_lingual_r": r["saved_cross_lingual_r"],
            "audit_cross_lingual_r": r["recomputed_cross_lingual_r"],
            "saved_mae": r["saved_mae"],
            "audit_mae": r["recomputed_mae"],
            "saved_rmse": r["saved_rmse"],
            "audit_rmse": r["recomputed_rmse"],
            "saved_bad_f1": r["saved_bad_f1"],
            "audit_bad_f1": t.get("f1_bad", 0.0),
            "saved_macro_f1": r["saved_macro_f1"],
            "audit_macro_f1": t.get("macro_f1", 0.0),
            "audit_precision_bad": t.get("precision_bad", 0.0),
            "audit_recall_bad": t.get("recall_bad", 0.0),
            "audit_precision_ok": t.get("precision_ok", 0.0),
            "audit_recall_ok": t.get("recall_ok", 0.0),
            "saved_aurc": r["saved_aurc"],
            "audit_aurc": r["recomputed_aurc"]
        })
        
    df_out = pd.DataFrame(recomp_rows)
    os.makedirs("research", exist_ok=True)
    csv_path = os.path.join("research", "metric_recomputation.csv")
    df_out.to_csv(csv_path, index=False)
    print(f"\n[OK] Saved independent metric recomputation table to {csv_path}")
