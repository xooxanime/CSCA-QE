"""
Diagnostic analysis of token error detection threshold sensitivity across models.
"""
import os
import sys
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.utils import get_device
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from src.model import CSCAQEModel

def run_threshold_diagnostics():
    device = get_device()
    tokenizer = QETokenizer(max_length=96)
    
    test_df = pd.read_parquet(os.path.join("data", "processed", "challenge.parquet"))
    seed = 42
    test_df_sample = test_df.sample(n=2500, random_state=seed).reset_index(drop=True)
    
    test_dataset = QEDataset(test_df_sample, tokenizer, is_train=False)
    collator = QECollator(pad_token_id=tokenizer.tokenizer.pad_token_id or 1)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collator)
    
    models = ["e2_multitask", "e3_consistency", "e4_ranking", "e5_uncertainty"]
    thresholds = [0.20, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.55]
    
    diag_results = []
    
    for m_name in models:
        ckpt = os.path.join("checkpoints", m_name, "best_model.pt")
        model = CSCAQEModel(predict_variance=(m_name == "e5_uncertainty")).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        
        all_true = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_labels = batch["token_labels"].to(device)
                
                out = model(input_ids=input_ids, attention_mask=attention_mask, return_loss=False)
                probs = torch.softmax(out["token_logits"], dim=-1)[:, :, 1].cpu().numpy()
                targets = token_labels.cpu().numpy()
                
                for i in range(len(targets)):
                    mask = targets[i] >= 0
                    if mask.sum() > 0:
                        all_true.extend(targets[i][mask])
                        all_probs.extend(probs[i][mask])
                        
        all_true = np.array(all_true)
        all_probs = np.array(all_probs)
        
        print(f"\n=== Threshold Diagnostics for {m_name} ===")
        print(f"Probabilities summary: Min={all_probs.min():.4f}, Mean={all_probs.mean():.4f}, Median={np.median(all_probs):.4f}, Max={all_probs.max():.4f}")
        
        best_f1 = 0.0
        best_th = 0.50
        
        for th in thresholds:
            preds = (all_probs >= th).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(all_true, preds, pos_label=1, average="binary", zero_division=0)
            macro_f1 = precision_recall_fscore_support(all_true, preds, average="macro", zero_division=0)[2]
            pred_count = np.sum(preds == 1)
            print(f"  Th={th:.2f} | Pred BAD: {pred_count:>5} ({pred_count/len(preds)*100:>5.2f}%) | Prec: {p:.4f} | Rec: {r:.4f} | BAD-F1: {f1:.4f} | Macro-F1: {macro_f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
                
            diag_results.append({
                "model": m_name,
                "threshold": th,
                "pred_bad_count": pred_count,
                "pred_bad_rate": pred_count / len(preds),
                "precision_bad": p,
                "recall_bad": r,
                "bad_f1": f1,
                "macro_f1": macro_f1
            })
            
        print(f"  --> Optimal Decision Threshold: {best_th:.2f} with BAD-F1 = {best_f1:.4f}")
        
    df = pd.DataFrame(diag_results)
    df.to_csv(os.path.join("research", "threshold_diagnostics.csv"), index=False)
    print("\nSaved research/threshold_diagnostics.csv")

if __name__ == "__main__":
    run_threshold_diagnostics()
