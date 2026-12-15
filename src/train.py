"""Unified training and evaluation pipeline for Indic QE experiments."""
import os
import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import time
import json
import yaml
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.utils import set_seed, get_device, get_logger
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from src.model import CSCAQEModel
from src.evaluate import evaluate_model

def train_experiment(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_name = cfg["experiment"]["name"]
    output_dir = os.path.join("experiments", exp_name)
    ckpt_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.join("results", "metrics"), exist_ok=True)
    os.makedirs(os.path.join("results", "predictions"), exist_ok=True)

    logger = get_logger(exp_name, os.path.join(output_dir, "train.log"))
    logger.info(f"Loaded config from {config_path}")
    logger.info(f"Experiment: {exp_name}")

    seed = cfg["training"].get("seed", 42)
    set_seed(seed)
    device = get_device()
    logger.info(f"Using device: {device}")

    # Build Tokenizer and Datasets
    encoder_name = cfg["model"]["name"]
    max_length = cfg["model"].get("max_length", 128)
    tokenizer = QETokenizer(model_name=encoder_name, max_length=max_length)

    data_dir = os.path.join("data", "processed")
    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(data_dir, "val.parquet"))
    test_df = pd.read_parquet(os.path.join(data_dir, "challenge.parquet"))

    # Optional fast eval subset for validation and test during training
    val_eval_size = cfg["training"].get("val_eval_size", 1000)
    if val_eval_size and val_eval_size < len(val_df):
        val_df_sample = val_df.sample(n=val_eval_size, random_state=seed).reset_index(drop=True)
    else:
        val_df_sample = val_df

    test_eval_size = cfg["training"].get("test_eval_size", 2500)
    if test_eval_size and test_eval_size < len(test_df):
        test_df_sample = test_df.sample(n=test_eval_size, random_state=seed).reset_index(drop=True)
    else:
        test_df_sample = test_df

    train_dataset = QEDataset(train_df, tokenizer, is_train=True)
    val_dataset = QEDataset(val_df_sample, tokenizer, is_train=False)
    test_dataset = QEDataset(test_df_sample, tokenizer, is_train=False)

    batch_size = cfg["training"].get("batch_size", 16)
    eval_batch_size = cfg["training"].get("eval_batch_size", 32)
    collator = QECollator(pad_token_id=tokenizer.tokenizer.pad_token_id or 1)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collator)

    logger.info(f"Datasets: Train={len(train_dataset)}, Val={len(val_dataset)}, Test(Challenge)={len(test_dataset)}")

    # Initialize Model
    loss_cfg = cfg["loss"]
    model = CSCAQEModel(
        encoder_name=encoder_name,
        dropout=cfg["model"].get("dropout", 0.1),
        predict_variance=cfg["model"].get("predict_variance", False),
        use_focal_token_loss=loss_cfg.get("use_focal_token_loss", False),
        bad_token_weight=loss_cfg.get("bad_token_weight", 3.5),
        regression_loss_type=loss_cfg.get("regression_loss_type", "smooth_l1"),
        consistency_weight=loss_cfg.get("consistency_weight", 0.0),
        ranking_weight=loss_cfg.get("ranking_weight", 0.0),
        token_weight=loss_cfg.get("token_weight", 0.0),
        regression_weight=loss_cfg.get("regression_weight", 1.0)
    ).to(device)

    # Optimizer and Scheduler
    epochs = cfg["training"].get("epochs", 3)
    lr = float(cfg["training"].get("learning_rate", 3e-5))
    weight_decay = float(cfg["training"].get("weight_decay", 0.01))
    grad_accum_steps = cfg["training"].get("gradient_accumulation_steps", 1)

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)

    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    warmup_steps = int(total_steps * cfg["training"].get("warmup_ratio", 0.1))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    logger.info(f"Total training steps: {total_steps}, Warmup steps: {warmup_steps}")

    best_val_pearson = -1.0
    best_ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    train_history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = {"total": 0.0, "reg": 0.0, "tok": 0.0, "cons": 0.0, "rank": 0.0}
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_labels = batch["token_labels"].to(device)
            da_mean = batch["da_mean"].to(device)
            lang_id = batch["lang_id"].to(device)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_labels=token_labels,
                da_mean=da_mean,
                lang_id=lang_id,
                return_loss=True
            )

            losses = out["losses"]
            loss = losses["loss_total"] / grad_accum_steps
            loss.backward()

            epoch_losses["total"] += losses["loss_total"].item()
            if "loss_regression" in losses:
                epoch_losses["reg"] += losses["loss_regression"].item()
            if "loss_token" in losses:
                epoch_losses["tok"] += losses["loss_token"].item()
            if "loss_consistency" in losses:
                epoch_losses["cons"] += losses["loss_consistency"].item()
            if "loss_ranking" in losses:
                epoch_losses["rank"] += losses["loss_ranking"].item()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                logger.info(f"Epoch {epoch}/{epochs} | Step {step + 1}/{len(train_loader)} | Loss: {losses['loss_total'].item():.4f}")

        # Mean epoch losses
        n_steps = len(train_loader)
        for k in epoch_losses:
            epoch_losses[k] /= n_steps

        # Evaluate on Validation
        val_metrics, _ = evaluate_model(model, val_loader, device)
        val_pearson = val_metrics["overall_sentence"]["pearson_r"]
        val_spearman = val_metrics["overall_sentence"]["spearman_rho"]
        val_bad_f1 = val_metrics["overall_token"].get("f1_bad", 0.0)

        logger.info(
            f"Epoch {epoch}/{epochs} | Loss: {epoch_losses['total']:.4f} "
            f"(Reg: {epoch_losses['reg']:.4f}, Tok: {epoch_losses['tok']:.4f}, "
            f"Cons: {epoch_losses['cons']:.4f}, Rank: {epoch_losses['rank']:.4f}) | "
            f"Val Pearson: {val_pearson:.4f} | Val Spearman: {val_spearman:.4f} | Val BAD-F1: {val_bad_f1:.4f}"
        )

        epoch_record = {
            "epoch": epoch,
            "losses": epoch_losses,
            "val_pearson": val_pearson,
            "val_spearman": val_spearman,
            "val_bad_f1": val_bad_f1
        }
        train_history.append(epoch_record)

        if val_pearson > best_val_pearson:
            best_val_pearson = val_pearson
            torch.save(model.state_dict(), best_ckpt_path)
            logger.info(f"Saved new best model checkpoint to {best_ckpt_path} (Val Pearson: {val_pearson:.4f})")

    total_train_time = time.time() - start_time
    logger.info(f"Training completed in {total_train_time / 60:.2f} minutes.")

    # Load best checkpoint for final evaluation on test set
    if os.path.exists(best_ckpt_path):
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
        logger.info(f"Loaded best checkpoint from {best_ckpt_path} for final evaluation.")

    logger.info("Running final evaluation on challenge test set...")
    eval_start = time.time()
    test_metrics, test_preds_df = evaluate_model(model, test_loader, device, is_challenge=True)
    eval_time = time.time() - eval_start

    # Save results
    metrics_file = os.path.join("results", "metrics", f"{exp_name}_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    preds_file = os.path.join("results", "predictions", f"{exp_name}_preds.csv")
    test_preds_df.to_csv(preds_file, index=False)

    history_file = os.path.join(output_dir, "train_log.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump({
            "history": train_history,
            "train_time_sec": total_train_time,
            "eval_time_sec": eval_time,
            "test_metrics": test_metrics
        }, f, indent=2)

    logger.info(f"Final Test Pearson r: {test_metrics['overall_sentence']['pearson_r']:.4f}")
    logger.info(f"Final Test Spearman rho: {test_metrics['overall_sentence']['spearman_rho']:.4f}")
    logger.info(f"Final Test Cross-Lingual r: {test_metrics['overall_sentence']['cross_lingual_r']:.4f}")
    logger.info(f"Final Test BAD-F1: {test_metrics['overall_token']['f1_bad']:.4f}")
    logger.info(f"Evaluation completed in {eval_time:.2f} seconds. Results saved.")

    return test_metrics

if __name__ == "__main__":
    if len(sys.argv) > 1:
        train_experiment(sys.argv[1])
    else:
        print("Usage: python src/train.py <config_path>")
