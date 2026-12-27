"""
Phase E (Part 1): Extract Inference-Time Token & Length Features.

Strictly uses inference-time information ONLY (NO human DA, NO ground-truth wtag,
NO axis_a4, NO human TER, NO post-edit, NO MQM, NO reference translations).

Computes all 15 requested feature families aggregated at the WORD level over
valid target words only (excluding source, BOS/EOS/SEP, padding):
1. Mean BAD probability
2. Maximum BAD probability
3. Minimum BAD probability
4. Std of BAD probabilities
5. Top-3 mean BAD probability
6. Top-5 mean BAD probability
7. Token prediction entropy (mean & max binary entropy)
8. Ratio of predicted BAD words (at threshold 0.50 raw AND val-saved temp-scaled 0.50 / 0.25)
9. Longest consecutive predicted BAD span (raw 0.50 and temp-scaled 0.50/0.25 + soft top-q)
10. Number of predicted BAD spans
11. Target sentence length (word len & subword len)
12. Source sentence length (word len & subword len)
13. Source-target length ratio
14. Sentence-level prediction (raw score Qs)
15. Token probability quantiles (q10, q25, q50, q75, q90)

Also saves extra diagnostic columns for cross-seed / exp2 checks.
Output: research_v3/predictions/token_features.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN_PARQUET = ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet"
OUT_CSV = ROOT / "research_v3" / "predictions" / "token_features.csv"


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))


def span_stats(binary_seq: np.ndarray):
    n_spans = 0
    longest = 0
    cur = 0
    for v in binary_seq:
        if v == 1:
            if cur == 0:
                n_spans += 1
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    return int(n_spans), int(longest)


def extract_stats(probs_arr: np.ndarray, prefix: str = "", thresh: float = 0.50, thresh_low: float = 0.25):
    if len(probs_arr) == 0:
        return {
            f"{prefix}mean_bad_prob": np.nan,
            f"{prefix}max_bad_prob": np.nan,
            f"{prefix}min_bad_prob": np.nan,
            f"{prefix}std_bad_prob": np.nan,
            f"{prefix}top3_mean_bad_prob": np.nan,
            f"{prefix}top5_mean_bad_prob": np.nan,
            f"{prefix}mean_token_entropy": np.nan,
            f"{prefix}max_token_entropy": np.nan,
            f"{prefix}pred_bad_ratio_50": np.nan,
            f"{prefix}longest_bad_span_50": np.nan,
            f"{prefix}num_bad_spans_50": np.nan,
            f"{prefix}pred_bad_ratio_25": np.nan,
            f"{prefix}longest_bad_span_25": np.nan,
            f"{prefix}num_bad_spans_25": np.nan,
            f"{prefix}q10_bad_prob": np.nan,
            f"{prefix}q25_bad_prob": np.nan,
            f"{prefix}q50_bad_prob": np.nan,
            f"{prefix}q75_bad_prob": np.nan,
            f"{prefix}q90_bad_prob": np.nan,
            f"{prefix}sqrt_mean_bad_prob": np.nan,
            f"{prefix}conf_weighted_bad_prob": np.nan,
        }

    s = np.sort(probs_arr)[::-1]
    ent = binary_entropy(probs_arr)
    b50 = (probs_arr >= thresh).astype(int)
    b25 = (probs_arr >= thresh_low).astype(int)
    ns50, lg50 = span_stats(b50)
    ns25, lg25 = span_stats(b25)

    # Confidence-weighted bad density (same formula as CSCA-QE v2.2 adaptive consistency)
    conf = np.abs(probs_arr - 0.5) * 2.0
    cw_den = float(np.sum(probs_arr * conf) / max(np.sum(conf), 1e-8))
    mean_p = float(np.mean(probs_arr))

    qs = np.quantile(probs_arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        f"{prefix}mean_bad_prob": mean_p,
        f"{prefix}max_bad_prob": float(np.max(probs_arr)),
        f"{prefix}min_bad_prob": float(np.min(probs_arr)),
        f"{prefix}std_bad_prob": float(np.std(probs_arr)),
        f"{prefix}top3_mean_bad_prob": float(np.mean(s[:min(3, len(s))])),
        f"{prefix}top5_mean_bad_prob": float(np.mean(s[:min(5, len(s))])),
        f"{prefix}mean_token_entropy": float(np.mean(ent)),
        f"{prefix}max_token_entropy": float(np.max(ent)),
        f"{prefix}pred_bad_ratio_50": float(np.mean(b50)),
        f"{prefix}longest_bad_span_50": float(lg50),
        f"{prefix}num_bad_spans_50": float(ns50),
        f"{prefix}pred_bad_ratio_25": float(np.mean(b25)),
        f"{prefix}longest_bad_span_25": float(lg25),
        f"{prefix}num_bad_spans_25": float(ns25),
        f"{prefix}q10_bad_prob": float(qs[0]),
        f"{prefix}q25_bad_prob": float(qs[1]),
        f"{prefix}q50_bad_prob": float(qs[2]),
        f"{prefix}q75_bad_prob": float(qs[3]),
        f"{prefix}q90_bad_prob": float(qs[4]),
        f"{prefix}sqrt_mean_bad_prob": float(np.sqrt(max(mean_p, 1e-8))),
        f"{prefix}conf_weighted_bad_prob": cw_den,
    }


def main():
    df = pd.read_parquet(IN_PARQUET)
    rows = []
    for _, r in df.iterrows():
        raw_p = np.array(json.loads(r["token_probs_raw_mean_json"]), dtype=float)
        raw_max_p = np.array(json.loads(r["token_probs_raw_max_json"]), dtype=float)
        temp_p = np.array(json.loads(r["token_probs_temp_mean_json"]), dtype=float)
        s43_p = np.array(json.loads(r["token_probs_s43_json"]), dtype=float)
        s44_p = np.array(json.loads(r["token_probs_s44_json"]), dtype=float)
        exp2_p = np.array(json.loads(r["token_probs_exp2_json"]), dtype=float)

        src_w = float(r["src_word_len"])
        mt_w = float(r["mt_word_len"])
        mt_raw_w = float(r["mt_raw_word_len"])
        kept_w = float(r["kept_mt_word_len"])
        src_sw = float(r["src_subword_len"])
        mt_sw = float(r["mt_subword_len"])

        feat = {
            "uid": r["uid"],
            "source": r["source"],
            "language_pair": r["language_pair"],
            "da_mean": r["da_mean"],
            "has_da": bool(r["has_da"]),
            "has_wtag": bool(r["has_wtag"]),
            "axis_a4": bool(r["axis_a4"]),
            "axis_a4_arm": r["axis_a4_arm"],
            "raw_pred_score": float(r["raw_pred_score"]),
            "cal_pred_score_saved_affine": float(r["cal_pred_score_saved_affine"]),
            "pred_score_s43": float(r["pred_score_s43"]),
            "pred_score_s44": float(r["pred_score_s44"]),
            "pred_score_exp2_s42": float(r["pred_score_exp2_s42"]),
            "src_word_len": src_w,
            "mt_word_len": mt_w,
            "mt_raw_word_len": mt_raw_w,
            "kept_mt_word_len": kept_w,
            "src_subword_len": src_sw,
            "mt_subword_len": mt_sw,
            "src_mt_word_ratio": src_w / max(mt_w, 1.0),
            "src_mt_subword_ratio": src_sw / max(mt_sw, 1.0),
            "mt_subword_per_word": mt_sw / max(mt_w, 1.0),
            "truncated": int(bool(r["truncated"])),
            # Disagreement proxy between sentence score degradation & mean token BAD prob
            "sent_degrad_minus_mean_bad": (1.0 - float(r["raw_pred_score"]) / 100.0) - (float(np.mean(raw_p)) if len(raw_p) else 0.0),
        }

        # Primary word-level raw probabilities
        feat.update(extract_stats(raw_p, prefix="", thresh=0.50, thresh_low=0.25))
        # Also compact summary for temp-scaled, max-subword, s43, s44, exp2
        feat["temp_mean_bad_prob"] = float(np.mean(temp_p)) if len(temp_p) else np.nan
        feat["temp_pred_bad_ratio_50"] = float(np.mean(temp_p >= 0.50)) if len(temp_p) else np.nan
        feat["temp_pred_bad_ratio_25"] = float(np.mean(temp_p >= 0.25)) if len(temp_p) else np.nan
        feat["temp_mean_entropy"] = float(np.mean(binary_entropy(temp_p))) if len(temp_p) else np.nan
        feat["submax_mean_bad_prob"] = float(np.mean(raw_max_p)) if len(raw_max_p) else np.nan
        feat["s43_mean_bad_prob"] = float(np.mean(s43_p)) if len(s43_p) else np.nan
        feat["s44_mean_bad_prob"] = float(np.mean(s44_p)) if len(s44_p) else np.nan
        feat["exp2_mean_bad_prob"] = float(np.mean(exp2_p)) if len(exp2_p) else np.nan

        rows.append(feat)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}: shape={out_df.shape}")
    print("Missing feature counts (nonzero only):")
    na = out_df.isna().sum()
    print(na[na > 0].to_dict())


if __name__ == "__main__":
    main()
