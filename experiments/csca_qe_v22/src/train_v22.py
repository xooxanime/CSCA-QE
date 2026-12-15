"""
Training & Evaluation Pipeline for CSCA-QE v2.2.

Strictly adheres to compute budget:
- Maximum 2 epochs per experiment
- Maximum 2 new architecture experiments:
  1. v22_exp1_attn_focal: Attention Pooling + Smooth L1 + Focal Loss + Balanced Sampling
  2. v22_exp2_full_csca:  Full v2.2 (Attn Pooling + Heteroscedastic NLL + Focal + Consistency + Ranking + Balanced Sampling)
- Validation-only calibration (Affine score calibration, Token Temperature Scaling, Threshold tau*)
- Exact matched 2,500-example challenge test slice evaluation
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model
from experiments.csca_qe_v22.src.evaluate_v22 import collect_predictions, evaluate_predictions

V22_CONFIGS = {
    "v22_exp1_attn_focal": {
        "description": "Attn Pooling + Smooth L1 + Focal Loss + LP-Balanced Sampling",
        "use_attention_pooling": True,
        "token_loss_type": "focal",
        "use_adaptive_consistency": False,
        "use_improved_ranking": False,
        "use_uncertainty": False,
        "regression_weight": 20.0,
        "token_weight": 2.0,
        "consistency_weight": 0.0,
        "ranking_weight": 0.0,
        "balanced_sampling": True
    },
    "v22_exp2_full_csca": {
        "description": "Full CSCA-QE v2.2 (Attn Pool + Heteroscedastic + Focal + Consistency + Ranking + Balanced)",
        "use_attention_pooling": True,
        "token_loss_type": "focal",
        "use_adaptive_consistency": True,
        "use_improved_ranking": True,
        "use_uncertainty": True,
        "regression_weight": 25.0,
        "token_weight": 2.0,
        "consistency_weight": 0.15,
        "ranking_weight": 0.20,
        "balanced_sampling": True
    }
}

def update_v22_registry(row_dict: dict, registry_path: str = "experiments/csca_qe_v22/v22_experiment_registry.csv"):
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    if os.path.exists(registry_path):
        df = pd.read_csv(registry_path)
        df = df[df["experiment_id"] != row_dict["experiment_id"]]
        df = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
    else:
        df = pd.DataFrame([row_dict])
    df.to_csv(registry_path, index=False)

def train_v22_experiment(
    exp_id: str,
    backbone_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 5e-5,
    seed: int = 42
):
    cfg = V22_CONFIGS[exp_id]
    print(f"\n==================================================================")
    print(f"CSCA-QE v2.2 Training: {exp_id} (Seed={seed}, Epochs={epochs})")
    print(f"Description: {cfg['description']}")
    print(f"==================================================================\n", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cpu")

    # 1. Load Data
    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")

    ref_preds = pd.read_csv("results/predictions/e1_regression_preds.csv")
    test_uids = set(ref_preds["uid"].tolist())
    df_challenge = pd.read_parquet("data/processed/challenge.parquet")
    df_test = df_challenge[df_challenge["uid"].isin(test_uids)].copy()
    df_test = df_test.set_index("uid").loc[ref_preds["uid"]].reset_index()

    val_sample = df_val.sample(n=1000, random_state=seed).reset_index(drop=True) if len(df_val) > 1000 else df_val

    qe_tok = QETokenizer(model_name=backbone_name, max_length=128)
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)

    train_ds = QEDataset(df_train, qe_tok, is_train=True)
    val_ds = QEDataset(val_sample, qe_tok, is_train=False)
    test_ds = QEDataset(df_test, qe_tok, is_train=False)

    if cfg["balanced_sampling"]:
        lp_counts = df_train["language_pair"].value_counts().to_dict()
        sample_weights = [1.0 / lp_counts[lp] for lp in df_train["language_pair"]]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(df_train), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collator)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)

    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    # 2. Model & Optimizer
    model = CSCAQEV22Model(
        encoder_name=backbone_name,
        use_attention_pooling=cfg["use_attention_pooling"],
        token_loss_type=cfg["token_loss_type"],
        use_adaptive_consistency=cfg["use_adaptive_consistency"],
        use_improved_ranking=cfg["use_improved_ranking"],
        use_uncertainty=cfg["use_uncertainty"],
        regression_weight=cfg["regression_weight"],
        token_weight=cfg["token_weight"],
        consistency_weight=cfg["consistency_weight"],
        ranking_weight=cfg["ranking_weight"]
    ).to(device)

    head_params = (
        list(model.regression_head.parameters()) +
        list(model.token_head.parameters()) +
        list(model.consistency_loss_fn.parameters()) +
        list(model.ranking_loss_fn.parameters())
    )
    if model.attn_pool is not None:
        head_params += list(model.attn_pool.parameters())

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": head_params, "lr": lr * 3.0}
    ], weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    best_val_r = -999.0
    ckpt_dir = "experiments/csca_qe_v22/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, f"{exp_id}_s{seed}_best.pt")
    train_history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ({len(train_loader)} batches) ---", flush=True)
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            res = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_labels=batch["token_labels"].to(device),
                da_mean=batch["da_mean"].to(device),
                language_pairs=batch["language_pair"],
                return_loss=True
            )
            losses = res["losses"]
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += losses["total_loss"].item()

            if step % 25 == 0 or step == 1 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | "
                    f"Tot: {losses['total_loss'].item():.3f} | Reg: {losses['regression_loss'].item():.4f} | "
                    f"Tok: {losses['token_loss'].item():.3f} | Cons: {losses['consistency_loss'].item():.4f} | "
                    f"Rank: {losses['ranking_loss'].item():.4f}",
                    flush=True
                )

        avg_loss = total_loss / max(len(train_loader), 1)
        val_preds = collect_predictions(model, val_loader, device)
        val_eval = evaluate_predictions(val_preds)
        val_r = val_eval["sentence"]["pearson_r"]
        val_auroc = val_eval["token_temp_calibrated"].get("auroc", 0.5)
        val_f1 = val_eval["token_temp_calibrated"].get("bad_f1", 0.0)
        print(f"Epoch {epoch} Val -> Loss: {avg_loss:.4f} | Val r: {val_r:.4f} | Val Token AUROC: {val_auroc:.4f} | Val BAD-F1: {val_f1:.4f} (T={val_eval['token_temperature']:.2f}, th={val_eval['optimal_threshold']:.2f})", flush=True)

        train_history.append({
            "epoch": epoch,
            "avg_loss": float(avg_loss),
            "val_pearson_r": float(val_r),
            "val_token_auroc": float(val_auroc),
            "val_bad_f1": float(val_f1)
        })

        if val_r > best_val_r:
            best_val_r = val_r
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  --> Saved best checkpoint (Val r={best_val_r:.4f})", flush=True)

    training_time = round(time.time() - start_time, 2)

    # 3. Load Best Checkpoint, Fit Validation Calibration, Evaluate Test
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    val_preds = collect_predictions(model, val_loader, device)
    val_eval = evaluate_predictions(val_preds)

    test_preds = collect_predictions(model, test_loader, device)
    test_eval = evaluate_predictions(
        test_preds,
        affine_params=tuple(val_eval["affine_params"]),
        token_temp=val_eval["token_temperature"],
        token_th=val_eval["optimal_threshold"]
    )

    res_dir = "experiments/csca_qe_v22/results"
    os.makedirs(res_dir, exist_ok=True)
    test_eval["predictions_df"].to_csv(os.path.join(res_dir, f"{exp_id}_s{seed}_preds.csv"), index=False)

    summary = {
        "experiment_id": exp_id,
        "seed": seed,
        "description": cfg["description"],
        "backbone": backbone_name,
        "epochs": epochs,
        "training_time_sec": training_time,
        "best_val_r": float(best_val_r),
        "val_affine_params": val_eval["affine_params"],
        "val_token_temperature": val_eval["token_temperature"],
        "val_optimal_threshold": val_eval["optimal_threshold"],
        "test_sentence_raw": test_eval["sentence"],
        "test_sentence_calibrated": test_eval["sentence_calibrated"],
        "test_token_raw_050": test_eval["token_raw_050"],
        "test_token_temp_050": test_eval["token_temp_050"],
        "test_token_temp_calibrated": test_eval["token_temp_calibrated"],
        "per_language": test_eval["per_language"],
        "macro_pearson_r": test_eval["macro_pearson_r"],
        "macro_spearman_rho": test_eval["macro_spearman_rho"],
        "cross_lingual_pearson_r": test_eval["cross_lingual_pearson_r"],
        "uncertainty": test_eval["uncertainty"],
        "train_history": train_history
    }

    with open(os.path.join(res_dir, f"{exp_id}_s{seed}_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    tok_c = test_eval["token_temp_calibrated"]
    tok_t05 = test_eval["token_temp_050"]
    unc = test_eval["uncertainty"]
    reg_row = {
        "experiment_id": f"{exp_id}_s{seed}",
        "architecture": cfg["description"],
        "backbone": "MiniLM-L12",
        "epochs": epochs,
        "seed": seed,
        "best_val_r": round(best_val_r, 4),
        "test_pearson_r": round(test_eval["sentence"]["pearson_r"], 4),
        "test_spearman_rho": round(test_eval["sentence"]["spearman_rho"], 4),
        "test_mae_raw": round(test_eval["sentence"]["mae"], 4),
        "test_mae_cal": round(test_eval["sentence_calibrated"]["mae"], 4),
        "test_rmse": round(test_eval["sentence"]["rmse"], 4),
        "macro_pearson_r": round(test_eval["macro_pearson_r"], 4),
        "macro_spearman_rho": round(test_eval["macro_spearman_rho"], 4),
        "cross_lingual_r": round(test_eval["cross_lingual_pearson_r"], 4),
        "bad_f1_temp_050": round(tok_t05.get("bad_f1", 0.0), 4),
        "bad_f1_calibrated": round(tok_c.get("bad_f1", 0.0), 4),
        "token_auroc": round(tok_c.get("auroc", 0.5), 4),
        "token_auprc": round(tok_c.get("auprc", 0.0), 4),
        "token_temp": round(val_eval["token_temperature"], 3),
        "calibrated_threshold": round(val_eval["optimal_threshold"], 2),
        "unc_spearman": round(unc["unc_error_spearman"], 4),
        "unc_std": round(unc["unc_std"], 4),
        "cov_90": round(unc["interval_coverage_90"], 4),
        "aurc": round(unc["aurc"], 4),
        "training_time_sec": training_time,
        "status": "COMPLETED"
    }
    update_v22_registry(reg_row)

    print(f"\n=== Test Results: {exp_id} (Seed={seed}) ===")
    print(f"  Pooled Pearson r: {test_eval['sentence']['pearson_r']:.4f} | Spearman: {test_eval['sentence']['spearman_rho']:.4f}")
    print(f"  Macro-Pearson r:  {test_eval['macro_pearson_r']:.4f} | Cross-Lingual r: {test_eval['cross_lingual_pearson_r']:.4f}")
    print(f"  MAE (raw -> cal): {test_eval['sentence']['mae']:.2f} -> {test_eval['sentence_calibrated']['mae']:.2f}")
    print(f"  Token AUROC:      {tok_c.get('auroc', 0):.4f} | AUPRC: {tok_c.get('auprc', 0):.4f}")
    print(f"  BAD-F1 (T-0.50):  {tok_t05.get('bad_f1', 0):.4f} | Calibrated BAD-F1: {tok_c.get('bad_f1', 0):.4f} (th={val_eval['optimal_threshold']:.2f})")
    print(f"  Unc Spearman:     {unc['unc_error_spearman']:.4f} | AURC: {unc['aurc']:.2f} | 90% Cov: {unc['interval_coverage_90']:.3f}")
    return summary

if __name__ == "__main__":
    train_v22_experiment("v22_exp1_attn_focal", epochs=2, batch_size=32, lr=5e-5, seed=42)
    train_v22_experiment("v22_exp2_full_csca", epochs=2, batch_size=32, lr=5e-5, seed=42)
