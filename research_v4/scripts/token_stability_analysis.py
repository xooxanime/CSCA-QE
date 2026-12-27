"""
Phase 2 - Section 4: Token Head Stability Analysis across MiniLM Seeds 42, 43, 44.

Analyzes research_v3/predictions/baseline_predictions.parquet (3,081 val rows;
3,050 valid DA; 662 wtag-annotated rows = 12,697 valid target words).

Computes per-seed and cross-seed:
- Word-level Token AUROC, AUPRC, BAD prevalence, precision/recall/F1 (@0.50 & @0.45 & optimal)
- Prediction distributions (mean, std, min, max, quantiles), entropy, Brier score, ECE
- Pairwise token probability correlations (word-level & segment-mean-level)
- Pairwise sentence prediction correlations
- Token classification agreement & Cohen's kappa
- Per-language mean_bad_prob correlation with DA and stability across seeds
- Performance of 3-seed averaged ensemble (both sentence & word-level token probs)

Output:
  research_v4/results/seed_stability.csv
  research_v4/results/seed_pairwise_agreement.csv
  research_v4/results/seed_per_language_stability.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_fscore_support,
    cohen_kappa_score, brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[2]
IN_PARQUET = ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet"
RES_DIR = ROOT / "research_v4" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def main():
    df = pd.read_parquet(IN_PARQUET)
    seeds = ["42", "43", "44"]
    col_map = {
        "42": ("raw_pred_score", "token_probs_raw_mean_json"),
        "43": ("pred_score_s43", "token_probs_s43_json"),
        "44": ("pred_score_s44", "token_probs_s44_json"),
    }

    # Verify identical word-level alignment across seeds
    word_probs_by_seed = {s: [] for s in seeds}
    word_gt = []
    seg_mean_probs = {s: [] for s in seeds}
    seg_lps = []
    seg_da = []

    for _, r in df.iterrows():
        gt = json.loads(r["token_labels_gt_json"])
        p42 = json.loads(r[col_map["42"][1]])
        p43 = json.loads(r[col_map["43"][1]])
        p44 = json.loads(r[col_map["44"][1]])
        assert len(gt) == len(p42) == len(p43) == len(p44), "Word alignment length mismatch!"
        seg_mean_probs["42"].append(float(np.mean(p42)) if len(p42) else np.nan)
        seg_mean_probs["43"].append(float(np.mean(p43)) if len(p43) else np.nan)
        seg_mean_probs["44"].append(float(np.mean(p44)) if len(p44) else np.nan)
        seg_lps.append(r["language_pair"])
        seg_da.append(r["da_mean"])
        for g, a, b, c in zip(gt, p42, p43, p44):
            if g >= 0:
                word_gt.append(int(g))
                word_probs_by_seed["42"].append(float(a))
                word_probs_by_seed["43"].append(float(b))
                word_probs_by_seed["44"].append(float(c))

    y_tok = np.array(word_gt, dtype=int)
    for s in seeds:
        word_probs_by_seed[s] = np.array(word_probs_by_seed[s], dtype=float)
    # 3-seed average ensemble
    word_probs_by_seed["ensemble_mean"] = (word_probs_by_seed["42"] + word_probs_by_seed["43"] + word_probs_by_seed["44"]) / 3.0

    # Sentence-level arrays
    da = df["da_mean"].values.astype(float)
    valid_da = ~np.isnan(da)
    sent_by_seed = {s: df[col_map[s][0]].values.astype(float) for s in seeds}
    sent_by_seed["ensemble_mean"] = (sent_by_seed["42"] + sent_by_seed["43"] + sent_by_seed["44"]) / 3.0

    # Per-seed metrics
    rows = []
    for s in seeds + ["ensemble_mean"]:
        wp = word_probs_by_seed[s]
        sp = sent_by_seed[s]
        auroc = float(roc_auc_score(y_tok, wp))
        auprc = float(average_precision_score(y_tok, wp))
        brier = float(brier_score_loss(y_tok, wp))
        ece = compute_ece(y_tok, wp)
        ent = float(np.mean(binary_entropy(wp)))

        # At 0.50 and at quantile-matched / best threshold
        p50, r50, f50, _ = precision_recall_fscore_support(y_tok, (wp >= 0.50).astype(int), labels=[0, 1], zero_division=0)
        best_f1, best_th = -1.0, 0.50
        for th in np.linspace(0.35, 0.55, 41):
            _, _, f_tmp, _ = precision_recall_fscore_support(y_tok, (wp >= th).astype(int), labels=[0, 1], zero_division=0)
            if f_tmp[1] > best_f1:
                best_f1, best_th = float(f_tmp[1]), float(th)

        sent_r = float(stats.pearsonr(da[valid_da], sp[valid_da])[0])
        sent_mae = float(np.mean(np.abs(da[valid_da] - sp[valid_da])))

        seg_m = np.array(seg_mean_probs[s] if s in seg_mean_probs else (np.array(seg_mean_probs["42"]) + np.array(seg_mean_probs["43"]) + np.array(seg_mean_probs["44"])) / 3.0)
        seg_r_da = float(stats.pearsonr(da[valid_da], seg_m[valid_da])[0])

        rows.append({
            "seed": s,
            "n_words": len(y_tok),
            "bad_prevalence": round(float(np.mean(y_tok)), 4),
            "word_auroc": round(auroc, 4),
            "word_auprc": round(auprc, 4),
            "prob_mean": round(float(np.mean(wp)), 4),
            "prob_std": round(float(np.std(wp)), 4),
            "prob_min": round(float(np.min(wp)), 4),
            "prob_max": round(float(np.max(wp)), 4),
            "mean_entropy": round(ent, 4),
            "brier_score": round(brier, 4),
            "ece_10bin": round(ece, 4),
            "bad_prec_050": round(float(p50[1]), 4),
            "bad_rec_050": round(float(r50[1]), 4),
            "bad_f1_050": round(float(f50[1]), 4),
            "best_bad_f1": round(best_f1, 4),
            "best_th": round(best_th, 3),
            "sent_pearson_r": round(sent_r, 4),
            "sent_mae": round(sent_mae, 4),
            "seg_mean_bad_da_r": round(seg_r_da, 4),
        })
    stab_df = pd.DataFrame(rows)
    stab_df.to_csv(RES_DIR / "seed_stability.csv", index=False)
    print("=== SEED STABILITY SUMMARY (Word-Level & Sentence-Level) ===")
    print(stab_df.to_string(index=False))

    # Pairwise correlations, agreement, Cohen's kappa
    pw_rows = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            s1, s2 = seeds[i], seeds[j]
            wp1, wp2 = word_probs_by_seed[s1], word_probs_by_seed[s2]
            sp1, sp2 = sent_by_seed[s1][valid_da], sent_by_seed[s2][valid_da]
            sm1, sm2 = np.array(seg_mean_probs[s1]), np.array(seg_mean_probs[s2])

            # Median-binarized agreement & kappa (since 0.50 is almost always 0 for s43/s44)
            b1_med = (wp1 >= np.median(wp1)).astype(int)
            b2_med = (wp2 >= np.median(wp2)).astype(int)
            b1_50 = (wp1 >= 0.50).astype(int)
            b2_50 = (wp2 >= 0.50).astype(int)

            pw_rows.append({
                "seed_a": s1, "seed_b": s2,
                "word_prob_pearson_r": round(float(stats.pearsonr(wp1, wp2)[0]), 4),
                "word_prob_spearman_rho": round(float(stats.spearmanr(wp1, wp2)[0]), 4),
                "seg_mean_bad_pearson_r": round(float(stats.pearsonr(sm1, sm2)[0]), 4),
                "sent_score_pearson_r": round(float(stats.pearsonr(sp1, sp2)[0]), 4),
                "agree_at_050": round(float(np.mean(b1_50 == b2_50)), 4),
                "kappa_at_050": round(float(cohen_kappa_score(b1_50, b2_50)), 4),
                "agree_at_median": round(float(np.mean(b1_med == b2_med)), 4),
                "kappa_at_median": round(float(cohen_kappa_score(b1_med, b2_med)), 4),
            })
    pw_df = pd.DataFrame(pw_rows)
    pw_df.to_csv(RES_DIR / "seed_pairwise_agreement.csv", index=False)
    print("\n=== PAIRWISE SEED AGREEMENT ===")
    print(pw_df.to_string(index=False))

    # Per-language stability across seeds
    lp_rows = []
    df_tmp = pd.DataFrame({
        "lp": seg_lps, "da": seg_da,
        "s42_sent": sent_by_seed["42"], "s43_sent": sent_by_seed["43"], "s44_sent": sent_by_seed["44"],
        "s42_bad": seg_mean_probs["42"], "s43_bad": seg_mean_probs["43"], "s44_bad": seg_mean_probs["44"],
    })
    for lp, grp in df_tmp.dropna(subset=["da"]).groupby("lp"):
        lp_rows.append({
            "language_pair": lp, "n": len(grp),
            "s42_sent_r": round(float(stats.pearsonr(grp["da"], grp["s42_sent"])[0]), 4),
            "s43_sent_r": round(float(stats.pearsonr(grp["da"], grp["s43_sent"])[0]), 4),
            "s44_sent_r": round(float(stats.pearsonr(grp["da"], grp["s44_sent"])[0]), 4),
            "s42_bad_da_r": round(float(stats.pearsonr(grp["da"], grp["s42_bad"])[0]), 4),
            "s43_bad_da_r": round(float(stats.pearsonr(grp["da"], grp["s43_bad"])[0]), 4),
            "s44_bad_da_r": round(float(stats.pearsonr(grp["da"], grp["s44_bad"])[0]), 4),
            "s42_bad_mean": round(float(grp["s42_bad"].mean()), 4),
            "s43_bad_mean": round(float(grp["s43_bad"].mean()), 4),
            "s44_bad_mean": round(float(grp["s44_bad"].mean()), 4),
        })
    lp_df = pd.DataFrame(lp_rows)
    lp_df.to_csv(RES_DIR / "seed_per_language_stability.csv", index=False)
    print("\n=== PER-LANGUAGE SEED STABILITY ===")
    print(lp_df.to_string(index=False))


if __name__ == "__main__":
    main()
