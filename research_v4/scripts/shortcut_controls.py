"""
Phase 2 - Section 3: Shortcut Learning Controls & Bilingual Sensitivity Probes.

Part 1: Feature-Shuffling & Removal Controls (5-fold source-grouped CV, N=3,050)
Part 2: Inference-Only Bilingual Sensitivity Diagnostics (Conditions A-G) on
        stratified 480-row validation subset (80/LP x 6 LPs) for BOTH:
        - MiniLM-L12 (v22_exp1_attn_focal_s42_best.pt)
        - XLM-R-Base (e7_adaptive_consistency_best.pt)

Outputs:
  research_v4/results/shortcut_controls.csv
  research_v4/results/bilingual_sensitivity_probes.csv
"""
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModel, AutoTokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model, LightweightAttentionPooling, HeteroscedasticSentenceHead, TokenErrorHead
from experiments.csca_qe_v2.src.model_v2 import CSCAQEV2Model, HeteroscedasticRegressionHead, TokenClassificationHeadV2

RES_DIR = ROOT / "research_v4" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
IN_CSV = ROOT / "research_v3" / "predictions" / "token_features.csv"

MINILM_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")
XLMR_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "xlmr_tok")

LENGTH_FEATURES = [
    "src_word_len", "mt_word_len", "src_mt_word_ratio",
    "src_subword_len", "mt_subword_len", "src_mt_subword_ratio", "mt_subword_per_word",
]
TOKEN_FEATURES = [
    "mean_bad_prob", "max_bad_prob", "min_bad_prob", "std_bad_prob",
    "top3_mean_bad_prob", "top5_mean_bad_prob",
    "mean_token_entropy", "max_token_entropy",
    "pred_bad_ratio_50", "longest_bad_span_50", "num_bad_spans_50",
    "pred_bad_ratio_25", "longest_bad_span_25", "num_bad_spans_25",
    "q10_bad_prob", "q25_bad_prob", "q50_bad_prob", "q75_bad_prob", "q90_bad_prob",
    "sqrt_mean_bad_prob", "conf_weighted_bad_prob",
    "sent_degrad_minus_mean_bad",
]


def eval_cv(df, num_cols, use_lp, reg_type, y, lps, groups):
    gkf = GroupKFold(n_splits=5)
    cols = num_cols + (["language_pair"] if use_lp else [])
    oof = np.zeros(len(df), dtype=float)
    for fold, (tr, te) in enumerate(gkf.split(df, y, groups=groups)):
        trs = []
        if num_cols:
            trs.append(("num", StandardScaler(), num_cols))
        if use_lp:
            trs.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"]))
        pre = ColumnTransformer(trs)
        reg = Ridge(alpha=10.0) if reg_type == "ridge" else GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42 + fold
        )
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(df.iloc[tr][cols], y[tr])
        oof[te] = np.clip(pipe.predict(df.iloc[te][cols]), 0.0, 100.0)

    r = float(stats.pearsonr(y, oof)[0]) if np.std(oof) > 1e-9 else 0.0
    mae = float(np.mean(np.abs(y - oof)))
    lp_rs = [float(stats.pearsonr(y[lps == lp], oof[lps == lp])[0]) for lp in np.unique(lps)]
    return round(mae, 4), round(r, 4), round(float(np.mean(lp_rs)), 4)


def derange_within_strata(df: pd.DataFrame, cols: list, strata_series: pd.Series, seed: int = 42):
    """Shuffle columns within strata ensuring no row keeps its original value if strata size > 1."""
    rng = np.random.RandomState(seed)
    out = df.copy()
    for _, idx in out.groupby(strata_series).groups.items():
        ix = np.array(list(idx))
        if len(ix) > 1:
            perm = np.roll(rng.permutation(ix), 1)
            # Ensure derangement (if roll collided, roll again)
            if np.any(perm == ix):
                perm = np.roll(ix, 1)
            out.loc[ix, cols] = out.loc[perm, cols].values
    return out


def run_part1_shortcut_controls():
    df = pd.read_csv(IN_CSV)
    df = df[df["has_da"] & df["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    df["norm_source"] = df["source"].astype(str).str.strip().str.lower()
    y = df["da_mean"].values.astype(float)
    lps = df["language_pair"].values
    groups = df["norm_source"].values

    len_q = pd.qcut(df["mt_word_len"].rank(method="first"), q=4, labels=False)
    lp_len_strata = df["language_pair"].astype(str) + "_" + len_q.astype(str)

    experiments = [
        ("full_C13_Qs_tok_len_lp", df, ["raw_pred_score"] + TOKEN_FEATURES + LENGTH_FEATURES, True),
        ("no_token_C11_Qs_len_lp", df, ["raw_pred_score"] + LENGTH_FEATURES, True),
        ("no_length_C9_Qs_lp", df, ["raw_pred_score"], True),
        ("no_lp_C10_Qs_len", df, ["raw_pred_score"] + LENGTH_FEATURES, False),
        ("no_Qs_C5_lp_len", df, LENGTH_FEATURES, True),
        ("shuffle_Qs_within_LP", derange_within_strata(df, ["raw_pred_score"], df["language_pair"], 42), ["raw_pred_score"] + LENGTH_FEATURES, True),
        ("shuffle_LP", derange_within_strata(df, ["language_pair"], pd.Series("all", index=df.index), 43), ["raw_pred_score"] + LENGTH_FEATURES, True),
        ("shuffle_len_within_LP", derange_within_strata(df, LENGTH_FEATURES, df["language_pair"], 44), ["raw_pred_score"] + LENGTH_FEATURES, True),
        ("shuffle_tok_within_LP_len", derange_within_strata(df, TOKEN_FEATURES, lp_len_strata, 45), ["raw_pred_score"] + TOKEN_FEATURES + LENGTH_FEATURES, True),
    ]

    rows = []
    for name, d_exp, ncols, use_lp in experiments:
        for rtype in ["ridge", "gbr"]:
            mae, r, mr = eval_cv(d_exp, ncols, use_lp, rtype, y, lps, groups)
            rows.append({"control": name, "regressor": rtype, "mae": mae, "pooled_r": r, "macro_r": mr})
            print(f"  {name:28s} | {rtype:5s} | MAE={mae:.4f} | r={r:.4f} | Macro-r={mr:.4f}", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES_DIR / "shortcut_controls.csv", index=False)


def load_minilm():
    cfg = AutoConfig.from_pretrained(MINILM_TOK_DIR, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MINILM_TOK_DIR, local_files_only=True)
    model = CSCAQEV22Model.__new__(CSCAQEV22Model)
    torch.nn.Module.__init__(model)
    model.use_attention_pooling = True
    model.use_uncertainty = False
    model.encoder = AutoModel.from_config(cfg)
    h = cfg.hidden_size
    model.attn_pool = LightweightAttentionPooling(h)
    model.regression_head = HeteroscedasticSentenceHead(h, dropout=0.1)
    model.token_head = TokenErrorHead(h, num_labels=2, dropout=0.1)
    sd = torch.load(str(ROOT / "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, tok


def load_xlmr_e7():
    cfg = AutoConfig.from_pretrained(XLMR_TOK_DIR, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(XLMR_TOK_DIR, local_files_only=True)
    model = CSCAQEV2Model.__new__(CSCAQEV2Model)
    torch.nn.Module.__init__(model)
    model.use_uncertainty = True
    model.encoder = AutoModel.from_config(cfg)
    h = cfg.hidden_size
    model.regression_head = HeteroscedasticRegressionHead(h, dropout=0.1)
    model.token_head = TokenClassificationHeadV2(h, num_labels=2, dropout=0.1)
    sd = torch.load(str(ROOT / "experiments/csca_qe_v2/checkpoints/e7_adaptive_consistency_best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, tok


def score_pairs(model, tok, sources, mts, batch_size=64):
    enc = tok(sources, mts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    n = len(sources)
    scores = []
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            out = model(enc["input_ids"][i:i + batch_size], enc["attention_mask"][i:i + batch_size], return_loss=False)
            scores.extend(out["score"].numpy().tolist())
    return np.array(scores, dtype=float)


def build_corrupted_conditions(df_sub: pd.DataFrame, seed: int = 42):
    rng = np.random.RandomState(seed)
    srcs = df_sub["source"].astype(str).tolist()
    mts = df_sub["mt"].astype(str).tolist()
    lps = df_sub["language_pair"].astype(str).values
    mt_lens = np.array([len(m.split()) for m in mts])
    n = len(df_sub)

    shuf_src = list(srcs)
    shuf_mt = list(mts)
    len_match_mt = list(mts)

    for lp in np.unique(lps):
        ix = np.where(lps == lp)[0]
        # Derangement for source
        p_src = rng.permutation(ix)
        for k in range(len(ix)):
            if srcs[p_src[k]] == srcs[ix[k]]:
                p_src[k] = ix[(k + 1) % len(ix)]
        for k, orig_i in enumerate(ix):
            shuf_src[orig_i] = srcs[p_src[k]]

        # Derangement for mt
        p_mt = rng.permutation(ix)
        for k in range(len(ix)):
            if mts[p_mt[k]] == mts[ix[k]]:
                p_mt[k] = ix[(k + 1) % len(ix)]
        for k, orig_i in enumerate(ix):
            shuf_mt[orig_i] = mts[p_mt[k]]

        # Length-matched mismatched mt (different source & different mt, closest mt_len)
        for orig_i in ix:
            cands = [j for j in ix if j != orig_i and srcs[j] != srcs[orig_i] and mts[j] != mts[orig_i]]
            best_j = min(cands, key=lambda j: abs(mt_lens[j] - mt_lens[orig_i]))
            len_match_mt[orig_i] = mts[best_j]

    # Assert zero accidental exact matches
    assert all(shuf_src[i] != srcs[i] for i in range(n)), "Source derangement collision!"
    assert all(shuf_mt[i] != mts[i] for i in range(n)), "MT derangement collision!"
    assert all(len_match_mt[i] != mts[i] for i in range(n)), "Length-matched MT collision!"

    return {
        "A_original_paired": (srcs, mts),
        "B_shuffled_src_same_mt": (shuf_src, mts),
        "C_same_src_shuffled_mt": (srcs, shuf_mt),
        "D_source_only": (srcs, [""] * n),
        "E_mt_only": ([""] * n, mts),
        "F_len_matched_mismatched": (srcs, len_match_mt),
    }


def run_part2_bilingual_probes():
    val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
    val = val[val["da_mean"].notna()].copy()
    # Stratified 80 rows per LP = 480 rows
    sub = pd.concat([g.sample(n=80, random_state=42) for _, g in val.groupby("language_pair")], ignore_index=True)
    conds = build_corrupted_conditions(sub, seed=42)

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    probe_rows = []
    for mname, loader in [("MiniLM_v22_Exp1_s42", load_minilm), ("XLM-R_v2_E7", load_xlmr_e7)]:
        t0 = time.time()
        model, tok = loader()
        orig_scores = score_pairs(model, tok, *conds["A_original_paired"], batch_size=32)
        print(f"\n--- Bilingual Sensitivity Probes: {mname} (N={len(sub)}) ---", flush=True)
        for cname, (s_list, m_list) in conds.items():
            sc = orig_scores if cname == "A_original_paired" else score_pairs(model, tok, s_list, m_list, batch_size=32)
            diff = sc - orig_scores
            corr_orig = float(stats.pearsonr(orig_scores, sc)[0]) if np.std(sc) > 1e-9 else 0.0
            if cname in ["B_shuffled_src_same_mt", "C_same_src_shuffled_mt", "F_len_matched_mismatched"]:
                pair_acc = float(np.mean(orig_scores > sc))
                y_bin = np.concatenate([np.ones(len(orig_scores)), np.zeros(len(sc))])
                auroc = float(roc_auc_score(y_bin, np.concatenate([orig_scores, sc])))
            else:
                pair_acc, auroc = np.nan, np.nan
            probe_rows.append({
                "model": mname, "condition": cname, "n": len(sub),
                "mean_score": round(float(np.mean(sc)), 3),
                "std_score": round(float(np.std(sc)), 3),
                "mean_shift_vs_orig": round(float(np.mean(diff)), 3),
                "mean_abs_diff_vs_orig": round(float(np.mean(np.abs(diff))), 3),
                "corr_with_orig": round(corr_orig, 4),
                "pair_acc_orig_gt_corrupt": round(pair_acc, 4) if not np.isnan(pair_acc) else np.nan,
                "auroc_orig_vs_corrupt": round(auroc, 4) if not np.isnan(auroc) else np.nan,
            })
            print(f"  {cname:26s} | mean={np.mean(sc):.2f}±{np.std(sc):.2f} | shift={np.mean(diff):+.2f} | |diff|={np.mean(np.abs(diff)):.2f} | r_orig={corr_orig:.4f} | PairAcc={pair_acc if not np.isnan(pair_acc) else 0:.3f}", flush=True)
        print(f"  Completed {mname} in {time.time() - t0:.1f}s", flush=True)

    pd.DataFrame(probe_rows).to_csv(RES_DIR / "bilingual_sensitivity_probes.csv", index=False)


def main():
    print("=== PART 1: FEATURE-SHUFFLING & REMOVAL CONTROLS ===")
    run_part1_shortcut_controls()
    print("\n=== PART 2: BILINGUAL SENSITIVITY PROBES (A-F) ===")
    run_part2_bilingual_probes()


if __name__ == "__main__":
    main()
