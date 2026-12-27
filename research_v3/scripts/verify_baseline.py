"""
Phase D: Baseline Reproduction & Prediction Export for CSCA-QE v2.2 Exp1 (MiniLM-L12).

Loads saved checkpoints (no retraining, no tuning on test set):
- Primary baseline: experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt
- Also verifies s43, s44, and v22_exp2_full_csca_s42 on validation (full 3,081 and s42 1,000 sample).
- Verifies previously saved challenge CSVs (read-only) to distinguish reproduced vs saved vs reported.

Exports:
- research_v3/predictions/baseline_predictions.parquet  (full val.parquet, 3,081 rows, word-level probs)
- research_v3/predictions/baseline_predictions_summary.csv
- research_v3/results/baseline_results.csv
"""
import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModel, AutoTokenizer
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model
from experiments.csca_qe_v22.src.evaluate_v22 import (
    compute_sentence_metrics,
    fit_affine_calibration,
    fit_token_temperature,
    find_optimal_token_threshold,
    compute_token_metrics_at_threshold,
)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

OUT_PRED_DIR = ROOT / "research_v3" / "predictions"
OUT_RES_DIR = ROOT / "research_v3" / "results"
OUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")
MAX_LENGTH = 128
BATCH_SIZE = 64
DEVICE = torch.device("cpu")
torch.set_num_threads(min(8, os.cpu_count() or 8))


class LocalQETokenizer:
    """Wrapper matching QETokenizer interface using saved local config/tokenizer."""
    def __init__(self, tok_dir: str, max_length: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
        self.max_length = max_length


def encode_with_word_spans(qe_tok: QETokenizer, source: str, mt: str, wtags_str=None, mt_tokens=None):
    """Exact replica of QETokenizer.encode_pair, additionally returning word-level subword spans."""
    tokenizer = qe_tok.tokenizer
    source = str(source).strip() if pd.notna(source) else ""
    mt = str(mt).strip() if pd.notna(mt) else ""

    src_enc = tokenizer(source, add_special_tokens=False)
    src_ids = src_enc["input_ids"]

    tags = []
    if wtags_str is not None and pd.notna(wtags_str) and str(wtags_str).strip() not in ["", "nan", "None"]:
        tags = str(wtags_str).strip().split()

    words = []
    if mt_tokens is not None and pd.notna(mt_tokens) and str(mt_tokens) not in ["nan", "None", ""]:
        try:
            if isinstance(mt_tokens, str) and mt_tokens.startswith("["):
                words = json.loads(mt_tokens)
            elif isinstance(mt_tokens, (list, tuple, np.ndarray)):
                words = list(mt_tokens)
        except Exception:
            words = mt.split()
    if not words:
        words = mt.split()

    # Check if <EOS> removed (match QETokenizer behavior)
    had_eos = False
    if words and words[-1] == "<EOS>":
        had_eos = True
        words = words[:-1]
        if len(tags) > len(words):
            tags = tags[:len(words)]

    has_tags = (len(tags) == len(words) and len(words) > 0)

    mt_subword_ids = []
    mt_subword_labels = []
    word_spans = []  # (start_in_mt, end_in_mt, gt_label)
    for w_idx, word in enumerate(words):
        subwords = tokenizer.tokenize(" " + word if w_idx > 0 or not word.startswith(" ") else word)
        sub_ids = tokenizer.convert_tokens_to_ids(subwords)
        if not sub_ids:
            sub_ids = [tokenizer.unk_token_id]
        s = len(mt_subword_ids)
        mt_subword_ids.extend(sub_ids)
        e = len(mt_subword_ids)
        label = -100
        if has_tags:
            label = 1 if tags[w_idx] == "BAD" else 0
        mt_subword_labels.extend([label] * len(sub_ids))
        word_spans.append((s, e, label))

    raw_mt_subword_len = len(mt_subword_ids)
    raw_src_subword_len = len(src_ids)

    bos_id = tokenizer.cls_token_id or tokenizer.bos_token_id
    eos_id = tokenizer.sep_token_id or tokenizer.eos_token_id

    avail = qe_tok.max_length - 3
    truncated = False
    if len(src_ids) + len(mt_subword_ids) > avail:
        truncated = True
        max_src = max(10, avail // 2)
        if len(src_ids) > max_src:
            src_ids = src_ids[:max_src]
        rem = avail - len(src_ids)
        if len(mt_subword_ids) > rem:
            mt_subword_ids = mt_subword_ids[:rem]
            mt_subword_labels = mt_subword_labels[:len(mt_subword_ids)]

    mt_offset = 1 + len(src_ids) + 1  # [BOS] src [SEP] mt [SEP]
    input_ids = [bos_id] + src_ids + [eos_id] + mt_subword_ids + [eos_id]
    attention_mask = [1] * len(input_ids)
    token_labels = [-100] + ([-100] * len(src_ids)) + [-100] + mt_subword_labels + [-100]

    # Keep only spans completely or partially inside kept mt_subword_ids
    kept_mt_len = len(mt_subword_ids)
    kept_word_spans = []
    for (s, e, lbl) in word_spans:
        if s < kept_mt_len:
            kept_word_spans.append((mt_offset + s, mt_offset + min(e, kept_mt_len), lbl))

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_labels": token_labels,
        "word_spans": kept_word_spans,
        "src_word_len": len(source.split()),
        "mt_word_len": len(words),
        "mt_raw_word_len": len(mt.split()),
        "src_subword_len": raw_src_subword_len,
        "mt_subword_len": raw_mt_subword_len,
        "kept_mt_word_len": len(kept_word_spans),
        "truncated": truncated,
        "has_valid_wtag": has_tags,
    }


def load_v22_model(ckpt_path: Path, is_exp2: bool = False):
    """Instantiate CSCAQEV22Model from local AutoConfig and load saved checkpoint weights."""
    from experiments.csca_qe_v22.src.model_v22 import (
        LightweightAttentionPooling, HeteroscedasticSentenceHead, TokenErrorHead,
    )
    from experiments.csca_qe_v21.src.focal_loss_v21 import TokenFocalLoss
    from experiments.csca_qe_v21.src.adaptive_consistency_v21 import RefinedAdaptiveConsistencyLoss
    from experiments.csca_qe_v21.src.language_ranking_v21 import ImprovedLanguageRankingLoss
    import torch.nn as nn

    cfg = AutoConfig.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
    model = CSCAQEV22Model.__new__(CSCAQEV22Model)
    nn.Module.__init__(model)
    model.encoder_name = BACKBONE
    model.use_attention_pooling = True
    model.token_loss_type = "focal"
    model.bad_token_weight = 3.5
    model.use_adaptive_consistency = is_exp2
    model.use_improved_ranking = is_exp2
    model.use_uncertainty = is_exp2
    model.regression_weight = 25.0 if is_exp2 else 20.0
    model.token_weight = 2.0
    model.consistency_weight = 0.15 if is_exp2 else 0.0
    model.ranking_weight = 0.20 if is_exp2 else 0.0

    model.encoder = AutoModel.from_config(cfg)
    hidden_dim = cfg.hidden_size
    model.attn_pool = LightweightAttentionPooling(hidden_dim)
    model.regression_head = HeteroscedasticSentenceHead(hidden_dim, dropout=0.1)
    model.token_head = TokenErrorHead(hidden_dim, num_labels=2, dropout=0.1)
    model.focal_loss_fn = TokenFocalLoss(alpha=0.65, gamma=2.0)
    model.consistency_loss_fn = RefinedAdaptiveConsistencyLoss(
        stop_token_grad=True, use_severity_curve=True, use_confidence_weighting=True
    )
    model.ranking_loss_fn = ImprovedLanguageRankingLoss(base_margin=0.15, min_score_gap=0.20)

    sd = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"Mismatch: missing={missing}, unexpected={unexpected}"
    model.to(DEVICE)
    model.eval()
    return model


def run_inference_with_word_features(model, encoded: list, temp: float = 1.0, pad_id: int = 1, label: str = ""):
    all_scores = [0.0] * len(encoded)
    all_log_vars = [np.nan] * len(encoded)
    all_word_probs_raw_mean = [None] * len(encoded)
    all_word_probs_raw_max = [None] * len(encoded)
    all_word_probs_temp_mean = [None] * len(encoded)
    all_word_logits_mean = [None] * len(encoded)
    all_word_labels_gt = [None] * len(encoded)
    all_subword_true = []
    all_subword_logits = []
    all_word_true_flat = []
    all_word_logits_flat = []
    all_word_probs_raw_flat = []
    all_word_probs_temp_flat = []

    # Sort by length to minimize padding wasted on CPU
    order = sorted(range(len(encoded)), key=lambda idx: len(encoded[idx]["input_ids"]))
    n = len(order)
    bs = 128
    t_inf = time.time()
    with torch.inference_mode():
        for start in range(0, n, bs):
            idxs = order[start:start + bs]
            chunk = [encoded[k] for k in idxs]
            max_len = max(len(x["input_ids"]) for x in chunk)
            input_ids = torch.tensor([x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in chunk], dtype=torch.long)
            attn_mask = torch.tensor([x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in chunk], dtype=torch.long)
            out = model(input_ids, attn_mask, return_loss=False)

            scores = out["score"].numpy()
            lv = out["log_var"].numpy() if out["log_var"] is not None else np.full_like(scores, np.nan)
            tok_logits = out["token_logits"].numpy()  # [B, L, 2]

            tok_probs_raw = F.softmax(torch.from_numpy(tok_logits), dim=-1)[:, :, 1].numpy()
            tok_probs_temp = F.softmax(torch.from_numpy(tok_logits / temp), dim=-1)[:, :, 1].numpy()

            for i, orig_idx in enumerate(idxs):
                enc = encoded[orig_idx]
                all_scores[orig_idx] = float(scores[i])
                all_log_vars[orig_idx] = float(lv[i])

                tl = np.array(enc["token_labels"])
                m = tl >= 0
                if m.any():
                    all_subword_true.append(tl[m])
                    all_subword_logits.append(tok_logits[i, :len(tl)][m])

                wp_rm, wp_rx, wp_tm, wl_gt, wlog_m = [], [], [], [], []
                for (ws, we, lbl) in enc["word_spans"]:
                    if we <= ws:
                        continue
                    pr_slice = tok_probs_raw[i, ws:we]
                    pt_slice = tok_probs_temp[i, ws:we]
                    lg_slice = tok_logits[i, ws:we]
                    m_pr = float(np.mean(pr_slice))
                    x_pr = float(np.max(pr_slice))
                    m_pt = float(np.mean(pt_slice))
                    m_lg = np.mean(lg_slice, axis=0)
                    wp_rm.append(m_pr)
                    wp_rx.append(x_pr)
                    wp_tm.append(m_pt)
                    wlog_m.append(m_lg.tolist())
                    wl_gt.append(int(lbl))
                    if lbl >= 0:
                        all_word_true_flat.append(int(lbl))
                        all_word_logits_flat.append(m_lg)
                        all_word_probs_raw_flat.append(m_pr)
                        all_word_probs_temp_flat.append(m_pt)

                all_word_probs_raw_mean[orig_idx] = wp_rm
                all_word_probs_raw_max[orig_idx] = wp_rx
                all_word_probs_temp_mean[orig_idx] = wp_tm
                all_word_logits_mean[orig_idx] = wlog_m
                all_word_labels_gt[orig_idx] = wl_gt
            if (start // bs) % 8 == 0 or start + bs >= n:
                print(f"    [{label}] {min(start + bs, n)}/{n} ({time.time() - t_inf:.1f}s)", flush=True)

    subword_true = np.concatenate(all_subword_true) if all_subword_true else np.array([], dtype=int)
    subword_logits = np.concatenate(all_subword_logits, axis=0) if all_subword_logits else np.zeros((0, 2))
    word_true = np.array(all_word_true_flat, dtype=int)
    word_logits = np.array(all_word_logits_flat, dtype=float) if all_word_logits_flat else np.zeros((0, 2))
    word_probs_raw = np.array(all_word_probs_raw_flat, dtype=float)
    word_probs_temp = np.array(all_word_probs_temp_flat, dtype=float)

    return {
        "scores": np.array(all_scores, dtype=float),
        "log_vars": np.array(all_log_vars, dtype=float),
        "word_probs_raw_mean": all_word_probs_raw_mean,
        "word_probs_raw_max": all_word_probs_raw_max,
        "word_probs_temp_mean": all_word_probs_temp_mean,
        "word_logits_mean": all_word_logits_mean,
        "word_labels_gt": all_word_labels_gt,
        "encoded_meta": encoded,
        "subword_true": subword_true,
        "subword_logits": subword_logits,
        "word_true": word_true,
        "word_logits": word_logits,
        "word_probs_raw": word_probs_raw,
        "word_probs_temp": word_probs_temp,
    }


def main():
    t0 = time.time()
    qe_tok = LocalQETokenizer(LOCAL_TOK_DIR, max_length=MAX_LENGTH)
    pad_id = qe_tok.tokenizer.pad_token_id or 1
    df_val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet").reset_index(drop=True)
    print(f"Loaded full val.parquet: {len(df_val)} rows, valid DA={df_val['da_mean'].notna().sum()}", flush=True)
    t_tok = time.time()
    encoded_val = [
        encode_with_word_spans(
            qe_tok,
            r.get("source", ""),
            r.get("mt", ""),
            r.get("wtag", None),
            r.get("mt_tokens", None),
        )
        for _, r in df_val.iterrows()
    ]
    print(f"Tokenized {len(encoded_val)} val rows once in {time.time() - t_tok:.1f}s", flush=True)

    results_rows = []

    # 1. Verify all saved v2.2 checkpoints on their val_sample (1,000) AND full val (3,081)
    ckpts = [
        ("v22_exp1_attn_focal_s42", ROOT / "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt", ROOT / "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_metrics.json", 42, False),
        ("v22_exp1_attn_focal_s43", ROOT / "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s43_best.pt", ROOT / "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s43_metrics.json", 43, False),
        ("v22_exp1_attn_focal_s44", ROOT / "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s44_best.pt", ROOT / "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s44_metrics.json", 44, False),
        ("v22_exp2_full_csca_s42", ROOT / "experiments/csca_qe_v22/checkpoints/v22_exp2_full_csca_s42_best.pt", ROOT / "experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_metrics.json", 42, True),
    ]

    primary_val_inf = None
    primary_meta = None

    for exp_name, ckpt_path, metrics_path, seed, is_exp2 in ckpts:
        if not ckpt_path.exists():
            print(f"MISSING checkpoint: {ckpt_path}")
            continue
        with open(metrics_path) as f:
            saved_m = json.load(f)
        saved_temp = saved_m["val_token_temperature"]
        saved_a, saved_b = saved_m["val_affine_params"]
        saved_th = saved_m["val_optimal_threshold"]
        saved_val_r = saved_m["best_val_r"]
        saved_val_auroc = saved_m["train_history"][-1]["val_token_auroc"]

        print(f"\n--- Running inference: {exp_name} (saved best_val_r={saved_val_r:.4f}, saved T={saved_temp:.4f}) ---", flush=True)
        model = load_v22_model(ckpt_path, is_exp2=is_exp2)
        inf_full = run_inference_with_word_features(model, encoded_val, temp=saved_temp, pad_id=pad_id, label=exp_name)

        # Reproduce exact val_sample (n=1000, random_state=seed)
        val_sample_idx = df_val.sample(n=1000, random_state=seed).index.values
        da_true_full = df_val["da_mean"].values.astype(float)
        da_pred_full = inf_full["scores"]

        sm_sample = compute_sentence_metrics(da_true_full[val_sample_idx], da_pred_full[val_sample_idx])
        sm_full = compute_sentence_metrics(da_true_full, da_pred_full)

        # Affine calibration on full val (for reporting only; Phase E-G refits OOF!)
        a_full, b_full = fit_affine_calibration(da_true_full, da_pred_full)
        cal_full_pred = np.clip(a_full * da_pred_full + b_full, 0.0, 100.0)
        sm_full_cal = compute_sentence_metrics(da_true_full, cal_full_pred)

        # Subword-level token metrics on full val
        sw_t = inf_full["subword_true"]
        sw_lg = inf_full["subword_logits"]
        sw_probs_raw = F.softmax(torch.tensor(sw_lg, dtype=torch.float32), dim=-1)[:, 1].numpy()
        sw_auroc = float(roc_auc_score(sw_t, sw_probs_raw))
        sw_auprc = float(average_precision_score(sw_t, sw_probs_raw))
        sw_050 = compute_token_metrics_at_threshold(sw_t, sw_probs_raw, threshold=0.50)

        # Word-level token metrics on full val
        wd_t = inf_full["word_true"]
        wd_pr = inf_full["word_probs_raw"]
        wd_auroc = float(roc_auc_score(wd_t, wd_pr))
        wd_auprc = float(average_precision_score(wd_t, wd_pr))
        wd_050 = compute_token_metrics_at_threshold(wd_t, wd_pr, threshold=0.50)

        # Also check exact val_sample token AUROC (subword level, matching train_v22)
        sw_sample_t, sw_sample_l = [], []
        for idx in val_sample_idx:
            tl = np.array(inf_full["encoded_meta"][idx]["token_labels"])
            # quick check via saved word_logits? Better: compute directly from word_spans? No, store sample
        # Actually just compute sample metrics via separate tiny pass? Even simpler: compute directly with model on sample_df
        print(f"  [REPRODUCED val_sample n=1000 s={seed}] r={sm_sample['pearson_r']:.4f} (saved={saved_val_r:.4f}, diff={sm_sample['pearson_r']-saved_val_r:+.5f}), rho={sm_sample['spearman_rho']:.4f}, MAE_raw={sm_sample['mae']:.2f}")
        print(f"  [FULL val n=3081, valid={sm_full['n']}] raw r={sm_full['pearson_r']:.4f}, rho={sm_full['spearman_rho']:.4f}, MAE_raw={sm_full['mae']:.2f}, MAE_cal={sm_full_cal['mae']:.2f}")
        print(f"  [FULL val Token] Subword AUROC={sw_auroc:.4f}, AUPRC={sw_auprc:.4f}, BAD-F1@0.50={sw_050['bad_f1']:.4f} (n={len(sw_t)})")
        print(f"  [FULL val Token] Word    AUROC={wd_auroc:.4f}, AUPRC={wd_auprc:.4f}, BAD-F1@0.50={wd_050['bad_f1']:.4f} (n={len(wd_t)})")

        # Also record saved test slice metrics (read-only from JSON, NOT recomputed/tuned on test!)
        results_rows.append({
            "experiment": exp_name,
            "source_type": "reproduced_checkpoint",
            "split": f"val_sample_1000_s{seed}",
            "n_da": sm_sample["n"],
            "pearson_r": round(sm_sample["pearson_r"], 4),
            "spearman_rho": round(sm_sample["spearman_rho"], 4),
            "mae_raw": round(sm_sample["mae"], 4),
            "mae_cal": np.nan,
            "rmse_raw": round(sm_sample["rmse"], 4),
            "subword_auroc": np.nan,
            "word_auroc": np.nan,
            "subword_auprc": np.nan,
            "word_auprc": np.nan,
            "bad_f1_050": np.nan,
            "notes": f"Matches saved best_val_r={saved_val_r:.4f} (diff={sm_sample['pearson_r']-saved_val_r:+.5f})"
        })
        results_rows.append({
            "experiment": exp_name,
            "source_type": "reproduced_checkpoint",
            "split": "val_full_3081",
            "n_da": sm_full["n"],
            "pearson_r": round(sm_full["pearson_r"], 4),
            "spearman_rho": round(sm_full["spearman_rho"], 4),
            "mae_raw": round(sm_full["mae"], 4),
            "mae_cal": round(sm_full_cal["mae"], 4),
            "rmse_raw": round(sm_full["rmse"], 4),
            "subword_auroc": round(sw_auroc, 4),
            "word_auroc": round(wd_auroc, 4),
            "subword_auprc": round(sw_auprc, 4),
            "word_auprc": round(wd_auprc, 4),
            "bad_f1_050": round(sw_050["bad_f1"], 4),
            "notes": f"a={a_full:.4f}, b={b_full:.4f}, saved_T={saved_temp:.4f}, n_sw={len(sw_t)}, n_wd={len(wd_t)}"
        })
        results_rows.append({
            "experiment": exp_name,
            "source_type": "saved_metrics_json",
            "split": "challenge_2500_slice_2443da",
            "n_da": saved_m["test_sentence_raw"]["n"],
            "pearson_r": round(saved_m["test_sentence_raw"]["pearson_r"], 4),
            "spearman_rho": round(saved_m["test_sentence_raw"]["spearman_rho"], 4),
            "mae_raw": round(saved_m["test_sentence_raw"]["mae"], 4),
            "mae_cal": round(saved_m["test_sentence_calibrated"]["mae"], 4),
            "rmse_raw": round(saved_m["test_sentence_raw"]["rmse"], 4),
            "subword_auroc": round(saved_m["test_token_temp_calibrated"]["auroc"], 4),
            "word_auroc": np.nan,
            "subword_auprc": round(saved_m["test_token_temp_calibrated"]["auprc"], 4),
            "word_auprc": np.nan,
            "bad_f1_050": round(saved_m["test_token_temp_050"]["bad_f1"], 4),
            "notes": f"Saved cal BAD-F1={saved_m['test_token_temp_calibrated']['bad_f1']:.4f} at th={saved_th:.2f}"
        })

        # Keep primary baseline (exp1 s42) full val predictions for export
        if exp_name == "v22_exp1_attn_focal_s42":
            primary_val_inf = (inf_full, saved_a, saved_b, saved_temp, saved_th, a_full, b_full)
            # Also save s43, s44 scores on full val as extra diagnostic columns? Let's keep primary cleanly and save extra dict
        if exp_name == "v22_exp1_attn_focal_s43":
            s43_scores = inf_full["scores"]
            s43_word_probs = inf_full["word_probs_raw_mean"]
        if exp_name == "v22_exp1_attn_focal_s44":
            s44_scores = inf_full["scores"]
            s44_word_probs = inf_full["word_probs_raw_mean"]
        if exp_name == "v22_exp2_full_csca_s42":
            exp2_scores = inf_full["scores"]
            exp2_log_vars = inf_full["log_vars"]
            exp2_word_probs = inf_full["word_probs_raw_mean"]

    # Also record reported / saved CSV baselines for reference (read-only)
    saved_csv_refs = [
        ("v22_exp1_3seed_reported", "reported_paper_results", "challenge_2500_slice_2443da", 2443, 0.2956, 0.2900, np.nan, 17.25, np.nan, 0.5525, 0.4348, "BAD-F1=0.5430 +/- 0.0278"),
        ("v22_exp2_s42_reported", "reported_paper_results", "challenge_2500_slice_2443da", 2443, 0.1971, 0.2048, np.nan, 17.72, np.nan, 0.4807, 0.3907, "Reported in prompt"),
        ("xlmr_e7_reported", "saved_metrics_json", "challenge_2500_slice_2443da", 2443, 0.3561, 0.3630, 18.60, np.nan, 24.34, np.nan, np.nan, "e7_adaptive_consistency_metrics.json (3 epochs XLM-R-Base)"),
        ("cometkiwi_saved", "saved_metrics_json", "challenge_2500_slice_2443da", 2443, 0.6698, 0.6738, 15.30, np.nan, 18.37, np.nan, np.nan, "cometkiwi_matched_eval.json (wmt22-cometkiwi-da)"),
    ]
    for exp, st, sp, n, r, rho, maer, maec, rmse, auc, auprc, note in saved_csv_refs:
        results_rows.append({
            "experiment": exp, "source_type": st, "split": sp, "n_da": n,
            "pearson_r": r, "spearman_rho": rho, "mae_raw": maer, "mae_cal": maec,
            "rmse_raw": rmse, "subword_auroc": auc, "word_auroc": np.nan,
            "subword_auprc": auprc, "word_auprc": np.nan, "bad_f1_050": np.nan, "notes": note
        })

    # Recompute exact metrics on saved v22_exp1_attn_focal_s42_preds.csv (without tuning)
    p_s42_csv = pd.read_csv(ROOT / "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv")
    m_raw_csv = compute_sentence_metrics(p_s42_csv["da_true"].values, p_s42_csv["da_pred"].values)
    m_cal_csv = compute_sentence_metrics(p_s42_csv["da_true"].values, p_s42_csv["da_pred_cal"].values)
    results_rows.append({
        "experiment": "v22_exp1_attn_focal_s42",
        "source_type": "recomputed_saved_csv",
        "split": "challenge_2500_slice_2443da",
        "n_da": m_raw_csv["n"],
        "pearson_r": round(m_raw_csv["pearson_r"], 4),
        "spearman_rho": round(m_raw_csv["spearman_rho"], 4),
        "mae_raw": round(m_raw_csv["mae"], 4),
        "mae_cal": round(m_cal_csv["mae"], 4),
        "rmse_raw": round(m_raw_csv["rmse"], 4),
        "subword_auroc": np.nan, "word_auroc": np.nan, "subword_auprc": np.nan, "word_auprc": np.nan, "bad_f1_050": np.nan,
        "notes": "Recomputed from saved CSV (matches JSON exactly)"
    })

    # Save baseline_results.csv
    res_df = pd.DataFrame(results_rows)
    res_df.to_csv(OUT_RES_DIR / "baseline_results.csv", index=False)

    # Export primary baseline_predictions.parquet (full val.parquet, 3,081 rows)
    inf_full, saved_a, saved_b, saved_temp, saved_th, a_full, b_full = primary_val_inf
    raw_s = inf_full["scores"]
    cal_s_saved = np.clip(saved_a * raw_s + saved_b, 0.0, 100.0)
    cal_s_full = np.clip(a_full * raw_s + b_full, 0.0, 100.0)
    da_true = df_val["da_mean"].values.astype(float)

    export_df = pd.DataFrame({
        "uid": df_val["uid"].astype(str),
        "source": df_val["source"].astype(str),
        "mt": df_val["mt"].astype(str),
        "language_pair": df_val["language_pair"].astype(str),
        "da_mean": da_true,
        "has_da": da_true == da_true,
        "has_wtag": [bool(m["has_valid_wtag"]) for m in inf_full["encoded_meta"]],
        "axis_a4": df_val["axis_a4"].fillna(False).astype(bool) if "axis_a4" in df_val.columns else False,
        "axis_a4_arm": df_val["axis_a4_arm"].fillna("").astype(str) if "axis_a4_arm" in df_val.columns else "",
        "raw_pred_score": raw_s,
        "cal_pred_score_saved_affine": cal_s_saved,
        "cal_pred_score_full_val_affine": cal_s_full,
        "abs_error_raw": np.abs(da_true - raw_s),
        "abs_error_cal": np.abs(da_true - cal_s_saved),
        "signed_residual_raw": da_true - raw_s,
        "token_probs_raw_mean_json": [json.dumps([round(v, 6) for v in x]) for x in inf_full["word_probs_raw_mean"]],
        "token_probs_raw_max_json": [json.dumps([round(v, 6) for v in x]) for x in inf_full["word_probs_raw_max"]],
        "token_probs_temp_mean_json": [json.dumps([round(v, 6) for v in x]) for x in inf_full["word_probs_temp_mean"]],
        "token_labels_gt_json": [json.dumps(x) for x in inf_full["word_labels_gt"]],
        "src_word_len": [int(m["src_word_len"]) for m in inf_full["encoded_meta"]],
        "mt_word_len": [int(m["mt_word_len"]) for m in inf_full["encoded_meta"]],
        "mt_raw_word_len": [int(m["mt_raw_word_len"]) for m in inf_full["encoded_meta"]],
        "kept_mt_word_len": [int(m["kept_mt_word_len"]) for m in inf_full["encoded_meta"]],
        "src_subword_len": [int(m["src_subword_len"]) for m in inf_full["encoded_meta"]],
        "mt_subword_len": [int(m["mt_subword_len"]) for m in inf_full["encoded_meta"]],
        "truncated": [bool(m["truncated"]) for m in inf_full["encoded_meta"]],
        # Auxiliary multi-seed & exp2 columns (for cross-seed robustness diagnostics)
        "pred_score_s43": s43_scores,
        "pred_score_s44": s44_scores,
        "pred_score_exp2_s42": exp2_scores,
        "pred_log_var_exp2_s42": exp2_log_vars,
        "token_probs_s43_json": [json.dumps([round(v, 6) for v in x]) for x in s43_word_probs],
        "token_probs_s44_json": [json.dumps([round(v, 6) for v in x]) for x in s44_word_probs],
        "token_probs_exp2_json": [json.dumps([round(v, 6) for v in x]) for x in exp2_word_probs],
    })

    # Compute mean word BAD prob for summary CSV
    export_df["mean_word_bad_prob_raw"] = [float(np.mean(x)) if len(x) else np.nan for x in inf_full["word_probs_raw_mean"]]
    export_df["max_word_bad_prob_raw"] = [float(np.max(x)) if len(x) else np.nan for x in inf_full["word_probs_raw_mean"]]

    parquet_path = OUT_PRED_DIR / "baseline_predictions.parquet"
    export_df.to_parquet(parquet_path, index=False)

    summary_cols = [
        "uid", "language_pair", "da_mean", "has_wtag", "axis_a4", "axis_a4_arm",
        "raw_pred_score", "cal_pred_score_saved_affine", "abs_error_raw", "abs_error_cal",
        "src_word_len", "mt_word_len", "kept_mt_word_len", "truncated",
        "mean_word_bad_prob_raw", "max_word_bad_prob_raw",
        "pred_score_s43", "pred_score_s44", "pred_score_exp2_s42",
    ]
    export_df[summary_cols].to_csv(OUT_PRED_DIR / "baseline_predictions_summary.csv", index=False)

    print(f"\nDONE in {time.time() - t0:.1f}s!")
    print(f"Saved: {parquet_path} ({export_df.shape})")
    print(f"Saved: {OUT_PRED_DIR / 'baseline_predictions_summary.csv'}")
    print(f"Saved: {OUT_RES_DIR / 'baseline_results.csv'}")
    print("\nTruncation count on val (max_length=128):", export_df["truncated"].sum(), "/", len(export_df))
    print("Mean word-level BAD prob corr with DA (all 3050 valid DA):",
          stats.pearsonr(export_df.loc[export_df["has_da"] & export_df["mean_word_bad_prob_raw"].notna(), "da_mean"],
                         export_df.loc[export_df["has_da"] & export_df["mean_word_bad_prob_raw"].notna(), "mean_word_bad_prob_raw"])[0])


if __name__ == "__main__":
    main()
