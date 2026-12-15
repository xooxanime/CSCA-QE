"""
Training and Experimental Suite for CSCA-QE v2.

Implements:
- E6:  Strong Pretrained Backbone + Original CSCA-QE Objectives
- E7:  E6 + Adaptive Cross-Signal Consistency (Severity-aware, confidence-weighted, stop-token-grad)
- E8:  E7 + Improved Language-Balanced Ranking (Within-language, z-score calibrated)
- E9:  E8 + Gradient Conflict Management (PCGrad / balanced scaling)
- E10: E9 + Uncertainty-Aware Task Fusion (Full enhanced CSCA-QE v2)
- Ablations: Individual component removals to quantify isolated contributions
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from pathlib import Path

# Add project roots
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from experiments.csca_qe_v2.src.model_v2 import CSCAQEV2Model
from experiments.csca_qe_v2.src.pcgrad import project_conflicting_gradients
from experiments.csca_qe_v2.src.evaluate_v2 import evaluate_v2_model

EXPERIMENT_CONFIGS = {
    "e6_strong_backbone": {
        "description": "Strong Pretrained Backbone + Original CSCA-QE objectives",
        "use_adaptive_consistency": False,
        "use_improved_ranking": False,
        "use_token_focal_loss": False,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": False,
        "use_pcgrad": False,
        "token_weight": 1.0,
        "consistency_weight": 0.1,
        "ranking_weight": 0.1
    },
    "e7_adaptive_consistency": {
        "description": "E6 + Adaptive Consistency (severity-aware, confidence-weighted, stop-token-grad)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": False,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": False,
        "token_weight": 3.0,
        "consistency_weight": 0.15,
        "ranking_weight": 0.1
    },
    "e8_improved_ranking": {
        "description": "E7 + Improved Language-Balanced Ranking (within-language, z-score normalized)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": True,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": False,
        "token_weight": 3.0,
        "consistency_weight": 0.15,
        "ranking_weight": 0.2
    },
    "e9_gradient_management": {
        "description": "E8 + Gradient-Conflict Management (PCGrad)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": True,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": True,
        "token_weight": 3.0,
        "consistency_weight": 0.15,
        "ranking_weight": 0.2
    },
    "e10_uncertainty_task_fusion": {
        "description": "Full CSCA-QE v2 (E9 + Uncertainty-Conditioned Consistency and Adaptive Fusion)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": True,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": True,
        "token_weight": 3.5,
        "consistency_weight": 0.2,
        "ranking_weight": 0.2
    },
    # Ablations
    "ablation_no_adaptive_consistency": {
        "description": "E10 without Adaptive Consistency (replaced with unconstrained v1 consistency)",
        "use_adaptive_consistency": False,
        "use_improved_ranking": True,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": False,
        "use_pcgrad": True,
        "token_weight": 3.5,
        "consistency_weight": 0.1,
        "ranking_weight": 0.2
    },
    "ablation_no_improved_ranking": {
        "description": "E10 without Improved Ranking (within-language ranking disabled)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": False,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": True,
        "token_weight": 3.5,
        "consistency_weight": 0.2,
        "ranking_weight": 0.0
    },
    "ablation_no_pcgrad": {
        "description": "E10 without PCGrad (standard multi-task gradient accumulation)",
        "use_adaptive_consistency": True,
        "use_improved_ranking": True,
        "use_token_focal_loss": True,
        "use_uncertainty": True,
        "stop_token_grad_in_consistency": True,
        "use_pcgrad": False,
        "token_weight": 3.5,
        "consistency_weight": 0.2,
        "ranking_weight": 0.2
    }
}

def train_experiment(
    exp_id: str,
    backbone_name: str = "FacebookAI/xlm-roberta-base",
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 3e-5,
    seed: int = 42,
    cometkiwi_checkpoint: str = None
):
    print(f"\n==================================================================")
    print(f"Starting CSCA-QE v2 Training: {exp_id}")
    config = EXPERIMENT_CONFIGS[exp_id]
    print(f"Description: {config['description']}")
    print(f"Backbone: {backbone_name} | Seed: {seed} | Epochs: {epochs}")
    print(f"==================================================================\n")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Data
    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")
    
    # Load exact 2500 test samples used in E1-E5
    ref_preds = pd.read_csv("results/predictions/e1_regression_preds.csv")
    test_uids = set(ref_preds["uid"].tolist())
    df_challenge = pd.read_parquet("data/processed/challenge.parquet")
    df_test = df_challenge[df_challenge["uid"].isin(test_uids)].copy()
    df_test = df_test.set_index("uid").loc[ref_preds["uid"]].reset_index()

    # 2. Tokenizer and Datasets
    qe_tok = QETokenizer(model_name=backbone_name, max_length=192)
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id)

    train_ds = QEDataset(df_train, qe_tok, is_train=True)
    val_ds = QEDataset(df_val, qe_tok, is_train=False)
    test_ds = QEDataset(df_test, qe_tok, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    # 3. Model
    model = CSCAQEV2Model(
        backbone_name=backbone_name,
        cometkiwi_checkpoint=cometkiwi_checkpoint,
        use_adaptive_consistency=config["use_adaptive_consistency"],
        use_improved_ranking=config["use_improved_ranking"],
        use_token_focal_loss=config["use_token_focal_loss"],
        use_uncertainty=config["use_uncertainty"],
        stop_token_grad_in_consistency=config["stop_token_grad_in_consistency"],
        token_weight=config["token_weight"],
        consistency_weight=config["consistency_weight"],
        ranking_weight=config["ranking_weight"]
    ).to(device)

    # Optimizer with differential learning rates (lower for encoder, higher for task heads)
    head_params = (
        list(model.regression_head.parameters()) +
        list(model.token_head.parameters()) +
        list(model.consistency_loss_fn.parameters()) +
        list(model.ranking_loss_fn.parameters())
    )
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": head_params, "lr": lr * 5.0}
    ], weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    best_val_r = -999.0
    best_checkpoint_path = f"experiments/csca_qe_v2/checkpoints/{exp_id}_best.pt"
    train_history = []

    use_pcgrad = config["use_pcgrad"]

    # 4. Training Loop
    start_time = time.time()
    for epoch in range(1, epochs + 1):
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

            if use_pcgrad:
                # PCGrad between regression, token, and ranking objectives
                task_losses = [
                    losses["regression_loss"],
                    losses["token_loss"] * config["token_weight"] if losses["token_loss"].item() > 0 else None,
                    losses["ranking_loss"] * config["ranking_weight"] if losses["ranking_loss"].item() > 0 else None
                ]
                task_losses = [l for l in task_losses if l is not None]
                project_conflicting_gradients(task_losses, list(model.parameters()))
            else:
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

            if step % 50 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Total: {losses['total_loss'].item():.3f} | Reg: {losses['regression_loss'].item():.3f} | Tok: {losses['token_loss'].item():.3f} | Cons: {losses['consistency_loss'].item():.4f} | Rank: {losses['ranking_loss'].item():.4f}")

        # Validation at epoch end
        val_eval = evaluate_v2_model(model, val_loader, device)
        val_r = val_eval["sentence"]["pearson_r"]
        val_bad_f1 = val_eval["token_optimal"]["bad_f1"]
        print(f"\n[Validation Epoch {epoch}] Pearson r = {val_r:.4f} | Spearman rho = {val_eval['sentence']['spearman_rho']:.4f} | Optimal BAD-F1 = {val_bad_f1:.4f} (th={val_eval['optimal_threshold']:.2f})")

        train_history.append({
            "epoch": epoch,
            "avg_loss": float(total_epoch_loss / max(n_steps, 1)),
            "val_pearson_r": val_r,
            "val_spearman_rho": val_eval["sentence"]["spearman_rho"],
            "val_bad_f1": val_bad_f1,
            "val_optimal_threshold": val_eval["optimal_threshold"]
        })

        if val_r > best_val_r:
            best_val_r = val_r
            torch.save(model.state_dict(), best_checkpoint_path)
            best_val_threshold = val_eval["optimal_threshold"]
            print(f"--> Saved new best checkpoint to {best_checkpoint_path} (Val r = {best_val_r:.4f})")

    # 5. Final Challenge Test Evaluation using Best Checkpoint
    print(f"\nEvaluating Best Checkpoint on untouched Challenge Test Set...")
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    test_eval = evaluate_v2_model(model, test_loader, device, val_optimal_threshold=best_val_threshold)

    # 6. Save Results
    res_dir = "experiments/csca_qe_v2/results"
    os.makedirs(res_dir, exist_ok=True)
    
    # Save predictions CSV
    preds_csv = os.path.join(res_dir, f"{exp_id}_preds.csv")
    test_eval["predictions_df"].to_csv(preds_csv, index=False)

    # Clean dict for JSON
    metrics_summary = {
        "experiment_id": exp_id,
        "description": config["description"],
        "backbone": backbone_name,
        "seed": seed,
        "epochs": epochs,
        "training_time_sec": round(time.time() - start_time, 2),
        "best_val_r": float(best_val_r),
        "val_calibrated_threshold": float(best_val_threshold),
        "test_sentence_metrics": test_eval["sentence"],
        "test_token_default_050": test_eval["token_default_050"],
        "test_token_calibrated": test_eval["token_optimal"],
        "test_cross_lingual_pearson_r": test_eval["cross_lingual_pearson_r"],
        "test_uncertainty_error_spearman": test_eval["uncertainty_error_spearman"],
        "train_history": train_history
    }

    metrics_json = os.path.join(res_dir, f"{exp_id}_metrics.json")
    with open(metrics_json, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n=== Test Results for {exp_id} ===")
    print(f"  Sentence Pearson r:        {test_eval['sentence']['pearson_r']:.4f}")
    print(f"  Sentence Spearman rho:     {test_eval['sentence']['spearman_rho']:.4f}")
    print(f"  Sentence MAE:              {test_eval['sentence']['mae']:.4f}")
    print(f"  Token BAD-F1 (default 0.50): {test_eval['token_default_050']['bad_f1']:.4f}")
    print(f"  Token BAD-F1 (calibrated): {test_eval['token_optimal']['bad_f1']:.4f} (th={best_val_threshold:.2f})")
    print(f"  Cross-Lingual Pearson r:   {test_eval['cross_lingual_pearson_r']:.4f}")
    print(f"  Uncertainty-Error Spearman: {test_eval['uncertainty_error_spearman']:.4f}")
    print(f"Saved metrics to {metrics_json} and predictions to {preds_csv}\n")

    return metrics_summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="e6_strong_backbone", choices=list(EXPERIMENT_CONFIGS.keys()))
    parser.add_argument("--backbone", type=str, default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cometkiwi_checkpoint", type=str, default=None)
    args = parser.parse_args()

    train_experiment(
        exp_id=args.exp,
        backbone_name=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        cometkiwi_checkpoint=args.cometkiwi_checkpoint
    )
