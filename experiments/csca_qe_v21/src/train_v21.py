"""
Training & Experiment Execution Pipeline for CSCA-QE v2.1.

Configurations:
- v21_a1_weighted_ce: Token task protection with class-weighted cross-entropy (w_bad=3.5)
- v21_a2_focal_loss:  Token task protection with Focal Loss (alpha=0.65, gamma=2.0)
- v21_b_adaptive_consistency: Refined adaptive consistency with stop-token-grad & severity curve
- v21_c_language_ranking:     Within-language balanced ranking with z-score normalization
- v21_d_full_csca_v21:        Full CSCA-QE v2.1 unified architecture
- v21_ablation_no_cons:       Ablation: Full without consistency loss
- v21_ablation_no_rank:       Ablation: Full without ranking loss
- v21_ablation_no_unc:        Ablation: Full without heteroscedastic uncertainty

Features:
- Maximum 3 epochs per experiment
- Validation-based early stopping / checkpoint selection
- Automatic logging to experiment_registry.csv
- Exact matched test slice (2,500 instances) evaluation
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from pathlib import Path

# Add project roots
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from experiments.csca_qe_v21.src.model_v21 import CSCAQEV21Model
from experiments.csca_qe_v21.src.evaluate_v21 import evaluate_v21_model

EXPERIMENT_V21_CONFIGS = {
    "v21_a1_weighted_ce": {
        "description": "Token Task Protection: Class-Weighted CE (w_bad=3.5)",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": False,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": False,
        "use_uncertainty": False,
        "regression_weight": 30.0,
        "token_weight": 1.5,
        "consistency_weight": 0.0,
        "ranking_weight": 0.0
    },
    "v21_a2_focal_loss": {
        "description": "Token Task Protection: Focal Loss (alpha=0.65, gamma=2.0)",
        "token_loss_type": "focal",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": False,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": False,
        "use_uncertainty": False,
        "regression_weight": 30.0,
        "token_weight": 1.5,
        "consistency_weight": 0.0,
        "ranking_weight": 0.0
    },
    "v21_b_adaptive_consistency": {
        "description": "Refined Adaptive Consistency (Stop-token-grad, Severity Sqrt, Gated)",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": True,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": False,
        "use_uncertainty": False,
        "regression_weight": 30.0,
        "token_weight": 1.5,
        "consistency_weight": 0.20,
        "ranking_weight": 0.0
    },
    "v21_c_language_ranking": {
        "description": "Language Generalization: Within-Language Z-Score Ranking",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": False,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": True,
        "use_uncertainty": False,
        "regression_weight": 30.0,
        "token_weight": 1.5,
        "consistency_weight": 0.0,
        "ranking_weight": 0.20
    },
    "v21_d_full_csca_v21": {
        "description": "Full CSCA-QE v2.1: Protected Token Head + Refined Consistency + Within-LP Ranking + Uncertainty",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": True,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": True,
        "use_uncertainty": True,
        "regression_weight": 30.0,
        "token_weight": 2.0,
        "consistency_weight": 0.20,
        "ranking_weight": 0.20
    },
    # Controlled Ablations
    "v21_ablation_no_cons": {
        "description": "Ablation: Full v2.1 without Consistency Regularization",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": False,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": True,
        "use_uncertainty": True,
        "regression_weight": 30.0,
        "token_weight": 2.0,
        "consistency_weight": 0.0,
        "ranking_weight": 0.20
    },
    "v21_ablation_no_rank": {
        "description": "Ablation: Full v2.1 without Language Ranking",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": True,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": False,
        "use_uncertainty": True,
        "regression_weight": 30.0,
        "token_weight": 2.0,
        "consistency_weight": 0.20,
        "ranking_weight": 0.0
    },
    "v21_ablation_no_unc": {
        "description": "Ablation: Full v2.1 without Uncertainty (Smooth L1 Regression)",
        "token_loss_type": "weighted_ce",
        "bad_token_weight": 3.5,
        "use_adaptive_consistency": True,
        "stop_token_grad_in_consistency": True,
        "use_improved_ranking": True,
        "use_uncertainty": False,
        "regression_weight": 30.0,
        "token_weight": 2.0,
        "consistency_weight": 0.20,
        "ranking_weight": 0.20
    }
}

def update_registry(row_dict: dict, registry_path: str = "experiments/csca_qe_v21/experiment_registry.csv"):
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    if os.path.exists(registry_path):
        df = pd.read_csv(registry_path)
        # Update or append without triggering pandas loc dtype coercion errors
        df = df[df["experiment_id"] != row_dict["experiment_id"]]
        df = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
    else:
        df = pd.DataFrame([row_dict])
    df.to_csv(registry_path, index=False)

def train_v21_experiment(
    exp_id: str,
    backbone_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 5e-5,
    seed: int = 42,
    patience: int = 3
):
    print(f"\n==================================================================")
    print(f"CSCA-QE v2.1 Training: {exp_id} (Seed={seed}, Epochs={epochs})")
    config = EXPERIMENT_V21_CONFIGS[exp_id]
    print(f"Description: {config['description']}")
    print(f"Backbone: {backbone_name} | LR: {lr} | Batch Size: {batch_size}")
    print(f"==================================================================\n")

    torch.manual_seed(seed)
    np.random.seed(seed)
    num_threads = min(8, os.cpu_count() or 8)
    torch.set_num_threads(num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Data
    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")

    # Exact matched 2,500 test slice used in E1-E7
    ref_preds = pd.read_csv("results/predictions/e1_regression_preds.csv")
    test_uids = set(ref_preds["uid"].tolist())
    df_challenge = pd.read_parquet("data/processed/challenge.parquet")
    df_test = df_challenge[df_challenge["uid"].isin(test_uids)].copy()
    df_test = df_test.set_index("uid").loc[ref_preds["uid"]].reset_index()

    # Fast validation subset (1,000 samples)
    if len(df_val) > 1000:
        val_sample = df_val.sample(n=1000, random_state=seed).reset_index(drop=True)
    else:
        val_sample = df_val

    # 2. Tokenizer and Loaders
    qe_tok = QETokenizer(model_name=backbone_name, max_length=128)
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)

    train_ds = QEDataset(df_train, qe_tok, is_train=True)
    val_ds = QEDataset(val_sample, qe_tok, is_train=False)
    test_ds = QEDataset(df_test, qe_tok, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    # 3. Model
    model = CSCAQEV21Model(
        encoder_name=backbone_name,
        token_loss_type=config["token_loss_type"],
        bad_token_weight=config["bad_token_weight"],
        use_adaptive_consistency=config["use_adaptive_consistency"],
        stop_token_grad_in_consistency=config["stop_token_grad_in_consistency"],
        use_improved_ranking=config["use_improved_ranking"],
        use_uncertainty=config["use_uncertainty"],
        regression_weight=config["regression_weight"],
        token_weight=config["token_weight"],
        consistency_weight=config["consistency_weight"],
        ranking_weight=config["ranking_weight"]
    ).to(device)

    # Optimizer with differential learning rates
    head_params = (
        list(model.regression_head.parameters()) +
        list(model.token_head.parameters()) +
        list(model.consistency_loss_fn.parameters()) +
        list(model.ranking_loss_fn.parameters())
    )
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": head_params, "lr": lr * 3.0}
    ], weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_r = -999.0
    best_val_th = 0.50
    ckpt_dir = "experiments/csca_qe_v21/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, f"{exp_id}_s{seed}_best.pt")
    train_history = []

    # 4. Training Loop (Max 3 Epochs)
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        print(f"\n--- Starting Epoch {epoch}/{epochs} ({len(train_loader)} batches) ---", flush=True)
        model.train()
        total_epoch_loss = 0.0
        n_steps = 0
        reg_losses, tok_losses, cons_losses, rank_losses = [], [], [], []

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_labels = batch["token_labels"].to(device)
            da_mean = batch["da_mean"].to(device)
            lps = batch["language_pair"]

            optimizer.zero_grad()
            res = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_labels=token_labels,
                da_mean=da_mean,
                language_pairs=lps,
                return_loss=True
            )
            losses = res["losses"]
            losses["total_loss"].backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_epoch_loss += losses["total_loss"].item()
            n_steps += 1
            reg_losses.append(losses["regression_loss"].item())
            tok_losses.append(losses["token_loss"].item())
            cons_losses.append(losses["consistency_loss"].item())
            rank_losses.append(losses["ranking_loss"].item())

            if step % 25 == 0 or step == 1 or step == len(train_loader):
                print(f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Total: {losses['total_loss'].item():.3f} | Reg: {losses['regression_loss'].item():.3f} | Tok: {losses['token_loss'].item():.3f} | Cons: {losses['consistency_loss'].item():.4f} | Rank: {losses['ranking_loss'].item():.4f}", flush=True)

        avg_loss = total_epoch_loss / max(n_steps, 1)

        # Validation at epoch end
        print(f"Running validation for Epoch {epoch}...", flush=True)
        val_eval = evaluate_v21_model(model, val_loader, device)
        val_r = val_eval["sentence"]["pearson_r"]
        val_rho = val_eval["sentence"]["spearman_rho"]
        val_bad_f1 = val_eval["token_calibrated"]["bad_f1"]
        opt_th = val_eval["optimal_threshold"]

        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Pearson r: {val_r:.4f} | Val Spearman rho: {val_rho:.4f} | Val BAD-F1: {val_bad_f1:.4f} (th={opt_th:.2f})")

        train_history.append({
            "epoch": epoch,
            "avg_loss": float(avg_loss),
            "val_pearson_r": float(val_r),
            "val_spearman_rho": float(val_rho),
            "val_bad_f1": float(val_bad_f1),
            "optimal_threshold": float(opt_th)
        })

        if val_r > best_val_r:
            best_val_r = val_r
            best_val_th = opt_th
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  --> Saved new best checkpoint to {best_ckpt_path} (Val r={best_val_r:.4f})")

    training_time = round(time.time() - start_time, 2)

    # 5. Final Evaluation on Challenge Test Slice using Best Checkpoint
    print(f"\nEvaluating Best Checkpoint on Matched 2,500 Test Slice (calibrated th={best_val_th:.2f})...")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    test_eval = evaluate_v21_model(model, test_loader, device, val_optimal_threshold=best_val_th)

    res_dir = "experiments/csca_qe_v21/results"
    os.makedirs(res_dir, exist_ok=True)

    # Save Predictions CSV
    preds_csv = os.path.join(res_dir, f"{exp_id}_s{seed}_preds.csv")
    test_eval["predictions_df"].to_csv(preds_csv, index=False)

    # Prepare Metrics Summary
    summary = {
        "experiment_id": exp_id,
        "seed": seed,
        "description": config["description"],
        "backbone": backbone_name,
        "epochs": epochs,
        "training_time_sec": training_time,
        "best_val_r": float(best_val_r),
        "val_calibrated_threshold": float(best_val_th),
        "test_sentence_metrics": test_eval["sentence"],
        "test_token_default_050": test_eval["token_default_050"],
        "test_token_calibrated": test_eval["token_calibrated"],
        "per_language": test_eval["per_language"],
        "macro_pearson_r": test_eval["macro_pearson_r"],
        "macro_spearman_rho": test_eval["macro_spearman_rho"],
        "cross_lingual_pearson_r": test_eval["cross_lingual_pearson_r"],
        "uncertainty_error_spearman": test_eval["uncertainty_error_spearman"],
        "risk_coverage": test_eval["risk_coverage"],
        "train_history": train_history
    }

    metrics_json = os.path.join(res_dir, f"{exp_id}_s{seed}_metrics.json")
    with open(metrics_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Update Registry
    tok_c = test_eval["token_calibrated"]
    tok_d = test_eval["token_default_050"]
    reg_row = {
        "experiment_id": f"{exp_id}_s{seed}",
        "architecture": config["description"],
        "token_loss": config["token_loss_type"],
        "use_adaptive_cons": config["use_adaptive_consistency"],
        "use_lang_ranking": config["use_improved_ranking"],
        "use_uncertainty": config["use_uncertainty"],
        "backbone": "MiniLM-L12",
        "epochs": epochs,
        "seed": seed,
        "best_val_r": round(best_val_r, 4),
        "test_pearson_r": round(test_eval["sentence"]["pearson_r"], 4),
        "test_spearman_rho": round(test_eval["sentence"]["spearman_rho"], 4),
        "test_mae": round(test_eval["sentence"]["mae"], 4),
        "test_rmse": round(test_eval["sentence"]["rmse"], 4),
        "bad_f1_default": round(tok_d["bad_f1"], 4),
        "bad_f1_calibrated": round(tok_c["bad_f1"], 4),
        "calibrated_threshold": round(best_val_th, 2),
        "token_auroc": round(tok_c["auroc"], 4),
        "token_auprc": round(tok_c["auprc"], 4),
        "macro_pearson_r": round(test_eval["macro_pearson_r"], 4),
        "cross_lingual_r": round(test_eval["cross_lingual_pearson_r"], 4),
        "uncertainty_corr": round(test_eval["uncertainty_error_spearman"], 4),
        "aurc": round(test_eval["risk_coverage"]["aurc"], 4),
        "training_time_sec": training_time,
        "status": "COMPLETED"
    }
    update_registry(reg_row)

    print(f"\n=== Test Results for {exp_id} (Seed={seed}) ===")
    print(f"  Sentence Pearson r:        {test_eval['sentence']['pearson_r']:.4f}")
    print(f"  Sentence Spearman rho:     {test_eval['sentence']['spearman_rho']:.4f}")
    print(f"  Sentence MAE:              {test_eval['sentence']['mae']:.4f}")
    print(f"  Token BAD-F1 (default 0.50): {tok_d['bad_f1']:.4f} (Rec={tok_d['bad_recall']:.4f})")
    print(f"  Token BAD-F1 (calibrated): {tok_c['bad_f1']:.4f} (th={best_val_th:.2f}, Rec={tok_c['bad_recall']:.4f})")
    print(f"  Token AUROC:               {tok_c['auroc']:.4f} | AUPRC: {tok_c['auprc']:.4f}")
    print(f"  Macro-Pearson r (across LPs): {test_eval['macro_pearson_r']:.4f}")
    print(f"  Cross-Lingual Pearson r:   {test_eval['cross_lingual_pearson_r']:.4f}")
    print(f"  Uncertainty-Error Spearman: {test_eval['uncertainty_error_spearman']:.4f} | AURC: {test_eval['risk_coverage']['aurc']:.4f}")
    print(f"  Training Time:             {training_time:.1f}s\n")

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="v21_d_full_csca_v21", choices=list(EXPERIMENT_V21_CONFIGS.keys()))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_v21_experiment(
        exp_id=args.exp,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed
    )
