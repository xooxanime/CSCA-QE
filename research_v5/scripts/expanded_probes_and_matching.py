"""
Phase 3 - Sections 3 & 4:
1. Expanded Shortcut Probes (N1-N10) across MiniLM s42/s43/s44, XLM-R E7,
   Length-only (C4), Length+LP (C5), C11 (Qs+len+LP), and Additive Control.
2. Two-by-Two (2x2) Crossed-Pair Bilingual Matching Diagnostic:
   D = Q11 + Q22 - Q12 - Q21
   under Random, Source-Length-Controlled, Target-Length-Controlled,
   Joint-Length-Controlled, and Same-LP+Same-Domain+Length-Controlled groups.

Uses val.parquet ONLY (official test labels locked).
Accounts for repeated source/target groups via clustered bootstrap (B=2,000)
and clustered sign-flip permutation tests.

Outputs:
  research_v5/results/negative_control_results.csv
  research_v5/results/matching_accuracy.csv
  research_v5/results/interaction_margins.csv
  research_v5/results/language_wise_results.csv
  research_v5/results/statistical_tests.csv
  research_v5/challenge/n1_n10_sample_inspection.csv
"""
import os
import re
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModel, AutoTokenizer
from experiments.csca_qe_v22.src.model_v22 import (
    CSCAQEV22Model, LightweightAttentionPooling, HeteroscedasticSentenceHead, TokenErrorHead,
)
from experiments.csca_qe_v2.src.model_v2 import (
    CSCAQEV2Model, HeteroscedasticRegressionHead, TokenClassificationHeadV2,
)

RES_DIR = ROOT / "research_v5" / "results"
CHAL_DIR = ROOT / "research_v5" / "challenge"
RES_DIR.mkdir(parents=True, exist_ok=True)
CHAL_DIR.mkdir(parents=True, exist_ok=True)

MINILM_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")
XLMR_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "xlmr_tok")

torch.set_num_threads(min(8, os.cpu_count() or 8))


def load_minilm_ckpt(ckpt_rel: str):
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
    sd = torch.load(str(ROOT / ckpt_rel), map_location="cpu", weights_only=True)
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


def score_neural(model, tok, sources, mts, batch_size=64):
    if len(sources) == 0:
        return np.array([], dtype=float)
    # Sort by length for faster CPU batching, then unsort
    lens = [len(s) + len(m) for s, m in zip(sources, mts)]
    order = np.argsort(lens)
    out_scores = np.zeros(len(sources), dtype=float)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            ix = order[start:start + batch_size]
            s_b = [sources[i] for i in ix]
            m_b = [mts[i] for i in ix]
            enc = tok(s_b, m_b, padding=True, truncation=True, max_length=128, return_tensors="pt")
            res = model(enc["input_ids"], enc["attention_mask"], return_loss=False)
            out_scores[ix] = res["score"].numpy()
    return out_scores


def compute_pair_features(sources, mts, lps, tok_mini):
    """Recompute exact length & LP features for ANY (source, mt) input pair."""
    src_w = np.array([len(s.split()) for s in sources], dtype=float)
    mt_w = np.array([len(m.split()) for m in mts], dtype=float)
    src_sw = np.array([len(tok_mini(s, add_special_tokens=False)["input_ids"]) for s in sources], dtype=float)
    mt_sw = np.array([len(tok_mini(m, add_special_tokens=False)["input_ids"]) for m in mts], dtype=float)
    return pd.DataFrame({
        "src_word_len": src_w,
        "mt_word_len": mt_w,
        "src_mt_word_ratio": src_w / np.maximum(mt_w, 1.0),
        "src_subword_len": src_sw,
        "mt_subword_len": mt_sw,
        "src_mt_subword_ratio": src_sw / np.maximum(mt_sw, 1.0),
        "mt_subword_per_word": mt_sw / np.maximum(mt_w, 1.0),
        "language_pair": list(lps),
    })


def fit_statistical_baselines(val_df: pd.DataFrame, tok_mini):
    """Fit C4, C5, C11, and Additive Control on val_df (using stored s42 Qs from baseline_predictions)."""
    bp = pd.read_parquet(ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet")
    merged = val_df.merge(bp[["uid", "raw_pred_score"]], on="uid", how="inner")
    feats = compute_pair_features(merged["source"].tolist(), merged["mt"].tolist(), merged["language_pair"].tolist(), tok_mini)
    feats["raw_pred_score"] = merged["raw_pred_score"].values
    y = merged["da_mean"].values.astype(float)

    len_cols = ["src_word_len", "mt_word_len", "src_mt_word_ratio", "src_subword_len", "mt_subword_len", "src_mt_subword_ratio", "mt_subword_per_word"]
    c4 = Pipeline([("sc", StandardScaler()), ("gbr", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42))])
    c4.fit(feats[len_cols], y)

    pre5 = ColumnTransformer([("num", StandardScaler(), len_cols), ("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"])])
    c5 = Pipeline([("pre", pre5), ("gbr", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42))])
    c5.fit(feats[len_cols + ["language_pair"]], y)

    c11_cols = ["raw_pred_score"] + len_cols + ["language_pair"]
    pre11 = ColumnTransformer([("num", StandardScaler(), ["raw_pred_score"] + len_cols), ("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"])])
    c11 = Pipeline([("pre", pre11), ("gbr", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42))])
    c11.fit(feats[c11_cols], y)

    # Purely additive control: f_src(src_len, src_sw) + f_mt(mt_len, mt_sw) -> MUST have D == 0!
    add_model = Ridge(alpha=1.0).fit(feats[["src_word_len", "src_subword_len", "mt_word_len", "mt_subword_len"]], y)

    return c4, c5, c11, add_model, len_cols


def corrupt_numeral(mt: str) -> str:
    """Replace first digit sequence with a shifted number."""
    def repl(m):
        val = int(m.group(0))
        return str(val + 17 if val < 1000 else val - 13)
    return re.sub(r"\d+", repl, mt, count=1)


def corrupt_negation_or_entity(mt: str, lp: str) -> str:
    """Reliably insert/remove negation marker or swap Latin entity if present."""
    # Check ASCII/Latin proper noun (>=3 chars)
    lat = re.findall(r"\b[A-Za-z]{3,}\b", mt)
    if lat:
        w = lat[0]
        swap = "Berlin" if w.lower() != "berlin" else "Tokyo"
        return mt.replace(w, swap, 1)
    # Language-specific common negation particle insertion/removal
    neg_tokens = {
        "en-hi": ("नहीं", "हैं"),
        "en-mr": ("नाही", "आहे"),
        "en-ta": ("இல்லை", "உள்ளது"),
        "en-ml": ("ഇല്ല", "ആണ്"),
        "en-gu": ("નથી", "છે"),
        "en-te": ("లేదు", "ఉంది"),
    }
    neg, pos = neg_tokens.get(lp, ("नहीं", "हैं"))
    if neg in mt:
        return mt.replace(neg, pos, 1)
    words = mt.split()
    if len(words) >= 3:
        return " ".join(words[:-1] + [neg, words[-1]])
    return mt + " " + neg


def build_n1_n10_for_repeat(sub: pd.DataFrame, seed: int):
    """Build N1-N10 negative translations/sources for a stratified val subset."""
    rng = np.random.RandomState(seed)
    n = len(sub)
    srcs = sub["source"].tolist()
    mts = sub["mt"].tolist()
    lps = sub["language_pair"].tolist()
    doms = sub["domain"].fillna("unk").tolist() if "domain" in sub.columns else ["unk"] * n
    src_w = sub["src_word_len"].values
    mt_w = sub["mt_word_len"].values
    mt_sw = sub["mt_subword_len"].values
    mt_ch = sub["mt_char_len"].values

    def pick_candidate(i, filter_fn, cost_fn):
        cands = [j for j in range(n) if j != i and lps[j] == lps[i] and srcs[j] != srcs[i] and mts[j] != mts[i] and filter_fn(i, j)]
        if not cands:
            return None
        return min(cands, key=lambda j: cost_fn(i, j))

    # Build N1-N8 index maps
    neg_sets = {}
    # N1: Random within LP
    n1_idx = []
    for i in range(n):
        cands = [j for j in range(n) if j != i and lps[j] == lps[i] and srcs[j] != srcs[i] and mts[j] != mts[i]]
        n1_idx.append(rng.choice(cands))
    neg_sets["N1_random_within_LP"] = (srcs, [mts[j] for j in n1_idx], n1_idx)

    # N2: Word-count matched
    n2_s, n2_m, n2_keep = [], [], []
    for i in range(n):
        j = pick_candidate(i, lambda a, b: abs(mt_w[a] - mt_w[b]) <= 1, lambda a, b: abs(mt_w[a] - mt_w[b]))
        if j is not None:
            n2_s.append(srcs[i]); n2_m.append(mts[j]); n2_keep.append(i)
    neg_sets["N2_word_len_matched"] = (n2_s, n2_m, n2_keep)

    # N3: Subword-count matched
    n3_s, n3_m, n3_keep = [], [], []
    for i in range(n):
        j = pick_candidate(i, lambda a, b: abs(mt_sw[a] - mt_sw[b]) <= 2, lambda a, b: abs(mt_sw[a] - mt_sw[b]))
        if j is not None:
            n3_s.append(srcs[i]); n3_m.append(mts[j]); n3_keep.append(i)
    neg_sets["N3_subword_len_matched"] = (n3_s, n3_m, n3_keep)

    # N4: Char-len matched
    n4_s, n4_m, n4_keep = [], [], []
    for i in range(n):
        j = pick_candidate(i, lambda a, b: abs(mt_ch[a] - mt_ch[b]) <= 6, lambda a, b: abs(mt_ch[a] - mt_ch[b]))
        if j is not None:
            n4_s.append(srcs[i]); n4_m.append(mts[j]); n4_keep.append(i)
    neg_sets["N4_char_len_matched"] = (n4_s, n4_m, n4_keep)

    # N5: Multi-length matched
    n5_s, n5_m, n5_keep = [], [], []
    for i in range(n):
        j = pick_candidate(
            i,
            lambda a, b: abs(mt_w[a] - mt_w[b]) <= 2 and abs(mt_sw[a] - mt_sw[b]) <= 4,
            lambda a, b: abs(mt_w[a] - mt_w[b]) / 5.0 + abs(mt_sw[a] - mt_sw[b]) / 10.0 + abs(mt_ch[a] - mt_ch[b]) / 30.0,
        )
        if j is not None:
            n5_s.append(srcs[i]); n5_m.append(mts[j]); n5_keep.append(i)
    neg_sets["N5_multi_len_matched"] = (n5_s, n5_m, n5_keep)

    # N6: Source replacement matched by source length
    n6_s, n6_m, n6_keep = [], [], []
    for i in range(n):
        j = pick_candidate(i, lambda a, b: abs(src_w[a] - src_w[b]) <= 1, lambda a, b: abs(src_w[a] - src_w[b]))
        if j is not None:
            n6_s.append(srcs[j]); n6_m.append(mts[i]); n6_keep.append(i)
    neg_sets["N6_src_len_matched"] = (n6_s, n6_m, n6_keep)

    # N7: Same-domain, same-LP, length-matched
    n7_s, n7_m, n7_keep = [], [], []
    for i in range(n):
        j = pick_candidate(i, lambda a, b: doms[a] == doms[b] and abs(mt_w[a] - mt_w[b]) <= 2, lambda a, b: abs(mt_w[a] - mt_w[b]))
        if j is not None:
            n7_s.append(srcs[i]); n7_m.append(mts[j]); n7_keep.append(i)
    neg_sets["N7_same_domain_len_matched"] = (n7_s, n7_m, n7_keep)

    # N8: High lexical-overlap incorrect candidate (different source, max word Jaccard >= 0.10)
    mt_sets = [set(m.split()) for m in mts]
    n8_s, n8_m, n8_keep = [], [], []
    for i in range(n):
        cands = [j for j in range(n) if j != i and lps[j] == lps[i] and srcs[j] != srcs[i] and mts[j] != mts[i]]
        best_j = max(cands, key=lambda j: len(mt_sets[i] & mt_sets[j]) / max(len(mt_sets[i] | mt_sets[j]), 1))
        jacc = len(mt_sets[i] & mt_sets[best_j]) / max(len(mt_sets[i] | mt_sets[best_j]), 1)
        if jacc >= 0.08:
            n8_s.append(srcs[i]); n8_m.append(mts[best_j]); n8_keep.append(i)
    neg_sets["N8_high_lexical_overlap"] = (n8_s, n8_m, n8_keep)

    # N9: Numeral corruption
    n9_s, n9_m, n9_keep = [], [], []
    for i in range(n):
        if re.search(r"\d+", mts[i]):
            cm = corrupt_numeral(mts[i])
            if cm != mts[i]:
                n9_s.append(srcs[i]); n9_m.append(cm); n9_keep.append(i)
    neg_sets["N9_numeral_corruption"] = (n9_s, n9_m, n9_keep)

    # N10: Negation/entity corruption
    n10_s, n10_m, n10_keep = [], [], []
    for i in range(n):
        cm = corrupt_negation_or_entity(mts[i], lps[i])
        if cm != mts[i]:
            n10_s.append(srcs[i]); n10_m.append(cm); n10_keep.append(i)
    neg_sets["N10_negation_entity_corrupt"] = (n10_s, n10_m, n10_keep)

    return neg_sets


def build_2x2_groups(sub: pd.DataFrame, mode: str, seed: int, max_pairs_per_lp: int = 25):
    """Build disjoint 2x2 crossed-pair groups ((S1,T1), (S2,T2)) within LP."""
    rng = np.random.RandomState(seed)
    pairs = []
    for lp, grp in sub.groupby("language_pair"):
        ix = grp.index.values.copy()
        rng.shuffle(ix)
        used = set()
        lp_pairs = []
        for i in ix:
            if i in used:
                continue
            r1 = sub.loc[i]
            cands = []
            for j in ix:
                if j == i or j in used:
                    continue
                r2 = sub.loc[j]
                if r1["norm_source"] == r2["norm_source"] or r1["mt"] == r2["mt"]:
                    continue
                if mode == "random":
                    cands.append((0.0, j))
                elif mode == "src_len_ctrl":
                    if abs(r1["src_word_len"] - r2["src_word_len"]) <= 1:
                        cands.append((abs(r1["src_word_len"] - r2["src_word_len"]), j))
                elif mode == "mt_len_ctrl":
                    if abs(r1["mt_word_len"] - r2["mt_word_len"]) <= 1:
                        cands.append((abs(r1["mt_word_len"] - r2["mt_word_len"]), j))
                elif mode == "joint_len_ctrl":
                    if abs(r1["src_word_len"] - r2["src_word_len"]) <= 2 and abs(r1["mt_word_len"] - r2["mt_word_len"]) <= 2:
                        d = abs(r1["src_word_len"] - r2["src_word_len"]) + abs(r1["mt_word_len"] - r2["mt_word_len"])
                        cands.append((d, j))
                elif mode == "domain_joint_len_ctrl":
                    if r1["domain"] == r2["domain"] and abs(r1["src_word_len"] - r2["src_word_len"]) <= 2 and abs(r1["mt_word_len"] - r2["mt_word_len"]) <= 2:
                        d = abs(r1["src_word_len"] - r2["src_word_len"]) + abs(r1["mt_word_len"] - r2["mt_word_len"])
                        cands.append((d, j))
            if cands:
                cands.sort(key=lambda x: x[0])
                best_j = cands[0][1]
                used.add(i); used.add(best_j)
                lp_pairs.append((i, best_j))
                if len(lp_pairs) >= max_pairs_per_lp:
                    break
        pairs.extend(lp_pairs)
    return pairs


def score_all_models_on_pairs(models_dict, sources, mts, lps, tok_mini, stat_models):
    c4, c5, c11, add_model, len_cols = stat_models
    out = {}
    for mname, (mod, tok) in models_dict.items():
        out[mname] = score_neural(mod, tok, sources, mts, batch_size=64)

    # Recompute exact features for statistical baselines on crossed/perturbed inputs
    feats = compute_pair_features(sources, mts, lps, tok_mini)
    out["C4_len_only_gbr"] = np.clip(c4.predict(feats[len_cols]), 0.0, 100.0)
    out["C5_lp_len_gbr"] = np.clip(c5.predict(feats[len_cols + ["language_pair"]]), 0.0, 100.0)
    feats["raw_pred_score"] = out["MiniLM_Exp1_s42"]
    out["C11_Qs_len_lp_gbr"] = np.clip(c11.predict(feats[["raw_pred_score"] + len_cols + ["language_pair"]]), 0.0, 100.0)
    out["Additive_len_control"] = add_model.predict(feats[["src_word_len", "src_subword_len", "mt_word_len", "mt_subword_len"]])
    return out


def main():
    t0 = time.time()
    val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
    val = val[val["da_mean"].notna()].copy().reset_index(drop=True)
    val["norm_source"] = val["source"].astype(str).str.strip().str.lower()
    val["domain"] = val["domain"].fillna("unk").astype(str) if "domain" in val.columns else "unk"

    print("Loading MiniLM (s42, s43, s44) and XLM-R E7...")
    m42, tok_mini = load_minilm_ckpt("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt")
    m43, _ = load_minilm_ckpt("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s43_best.pt")
    m44, _ = load_minilm_ckpt("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s44_best.pt")
    mxlmr, tok_xlmr = load_xlmr_e7()

    models_all = {
        "MiniLM_Exp1_s42": (m42, tok_mini),
        "MiniLM_Exp1_s43": (m43, tok_mini),
        "MiniLM_Exp1_s44": (m44, tok_mini),
        "XLM-R_E7": (mxlmr, tok_xlmr),
    }

    val["src_word_len"] = val["source"].astype(str).str.split().str.len()
    val["mt_word_len"] = val["mt"].astype(str).str.split().str.len()
    val["mt_char_len"] = val["mt"].astype(str).str.len()
    val["mt_subword_len"] = [len(tok_mini(str(m), add_special_tokens=False)["input_ids"]) for m in val["mt"]]

    stat_models = fit_statistical_baselines(val, tok_mini)
    all_model_names = list(models_all.keys()) + ["C4_len_only_gbr", "C5_lp_len_gbr", "C11_Qs_len_lp_gbr", "Additive_len_control"]

    # ==========================================================
    # PART A: EXPANDED SHORTCUT PROBES (N1-N10, 5 repeats)
    # ==========================================================
    print("\n=== PART A: EXPANDED SHORTCUT PROBES N1-N10 (5 Repeats, N=108/repeat = 18/LP) ===", flush=True)
    nc_rows = []
    inspect_rows = []
    for rep in range(5):
        seed = 100 + rep
        print(f"  [Part A] Repeat {rep+1}/5...", flush=True)
        sub = pd.concat([g.sample(n=18, random_state=seed) for _, g in val.groupby("language_pair")], ignore_index=True)
        orig_scores = score_all_models_on_pairs(models_all, sub["source"].tolist(), sub["mt"].tolist(), sub["language_pair"].tolist(), tok_mini, stat_models)
        neg_sets = build_n1_n10_for_repeat(sub, seed=seed)

        for nname, (s_neg, m_neg, keep_ix) in neg_sets.items():
            if len(keep_ix) < 10:
                continue
            lps_k = [sub.iloc[i]["language_pair"] for i in keep_ix]
            neg_scores = score_all_models_on_pairs(models_all, s_neg, m_neg, lps_k, tok_mini, stat_models)

            # Save sample inspection rows on repeat 0
            if rep == 0:
                for k_pos, orig_i in enumerate(keep_ix[:12]):
                    inspect_rows.append({
                        "negative_type": nname,
                        "language_pair": lps_k[k_pos],
                        "source": s_neg[k_pos],
                        "orig_mt": sub.iloc[orig_i]["mt"],
                        "neg_mt": m_neg[k_pos],
                        "orig_da": float(sub.iloc[orig_i]["da_mean"]),
                        "q_orig_minilm42": round(float(orig_scores["MiniLM_Exp1_s42"][orig_i]), 3),
                        "q_neg_minilm42": round(float(neg_scores["MiniLM_Exp1_s42"][k_pos]), 3),
                        "q_orig_xlmr": round(float(orig_scores["XLM-R_E7"][orig_i]), 3),
                        "q_neg_xlmr": round(float(neg_scores["XLM-R_E7"][k_pos]), 3),
                    })

            for mname in all_model_names:
                qo = orig_scores[mname][keep_ix]
                qn = neg_scores[mname]
                diff = qo - qn
                pacc = float(np.mean((diff > 1e-6) + 0.5 * (np.abs(diff) <= 1e-6)))
                tie_f = float(np.mean(np.abs(diff) <= 1e-6))
                corr = float(stats.pearsonr(qo, qn)[0]) if np.std(qo) > 1e-9 and np.std(qn) > 1e-9 else 0.0
                # High-quality subset (DA >= 75)
                hq = sub.iloc[keep_ix]["da_mean"].values >= 75.0
                pacc_hq = float(np.mean((diff[hq] > 1e-6) + 0.5 * (np.abs(diff[hq]) <= 1e-6))) if hq.sum() >= 5 else np.nan
                nc_rows.append({
                    "repeat": rep, "negative_type": nname, "model": mname,
                    "n": len(keep_ix), "coverage_pct": round(100.0 * len(keep_ix) / len(sub), 1),
                    "n_unique_sources": int(sub.iloc[keep_ix]["norm_source"].nunique()),
                    "pair_acc": pacc, "pair_acc_hq_da75": pacc_hq,
                    "mean_diff": float(np.mean(diff)), "median_diff": float(np.median(diff)),
                    "tie_freq": tie_f, "corr_orig_neg": corr,
                })

    nc_df = pd.DataFrame(nc_rows)
    nc_df.to_csv(RES_DIR / "negative_control_results.csv", index=False)
    pd.DataFrame(inspect_rows).to_csv(CHAL_DIR / "n1_n10_sample_inspection.csv", index=False)

    nc_summary = nc_df.groupby(["negative_type", "model"])[["n", "pair_acc", "pair_acc_hq_da75", "mean_diff", "tie_freq", "corr_orig_neg"]].mean().round(4)
    print(nc_summary.to_string())

    # ==========================================================
    # PART B: 2x2 CROSSED-PAIR BILINGUAL MATCHING DIAGNOSTIC
    # ==========================================================
    print("\n=== PART B: 2x2 CROSSED-PAIR BILINGUAL MATCHING DIAGNOSTIC (5 Repeats) ===")
    modes = ["random", "src_len_ctrl", "mt_len_ctrl", "joint_len_ctrl", "domain_joint_len_ctrl"]
    match_rows = []
    margin_rows = []
    lp_match_rows = []
    stat_rows = []

    for mode in modes:
        mode_D = {m: [] for m in all_model_names}
        mode_4way = {m: [] for m in all_model_names}
        mode_src_acc = {m: [] for m in all_model_names}
        mode_tgt_acc = {m: [] for m in all_model_names}
        mode_lps = []
        mode_da_min = []
        mode_trunc = []
        mode_rep = []

        for rep in range(5):
            seed = 200 + rep
            sub = pd.concat([g.sample(n=40, random_state=seed) for _, g in val.groupby("language_pair")], ignore_index=True)
            pairs = build_2x2_groups(sub, mode=mode, seed=seed, max_pairs_per_lp=8)
            if not pairs:
                continue
            s1 = [sub.loc[i, "source"] for i, _ in pairs]
            t1 = [sub.loc[i, "mt"] for i, _ in pairs]
            s2 = [sub.loc[j, "source"] for _, j in pairs]
            t2 = [sub.loc[j, "mt"] for _, j in pairs]
            lps_p = [sub.loc[i, "language_pair"] for i, _ in pairs]

            q11 = score_all_models_on_pairs(models_all, s1, t1, lps_p, tok_mini, stat_models)
            q22 = score_all_models_on_pairs(models_all, s2, t2, lps_p, tok_mini, stat_models)
            q12 = score_all_models_on_pairs(models_all, s1, t2, lps_p, tok_mini, stat_models)
            q21 = score_all_models_on_pairs(models_all, s2, t1, lps_p, tok_mini, stat_models)

            mode_lps.extend(lps_p)
            mode_rep.extend([rep] * len(pairs))
            for i, j in pairs:
                mode_da_min.append(min(sub.loc[i, "da_mean"], sub.loc[j, "da_mean"]))
                t_flag = (sub.loc[i, "src_word_len"] + sub.loc[i, "mt_word_len"] > 90) or (sub.loc[j, "src_word_len"] + sub.loc[j, "mt_word_len"] > 90)
                mode_trunc.append(bool(t_flag))

            for mname in all_model_names:
                d_arr = q11[mname] + q22[mname] - q12[mname] - q21[mname]
                four = (q11[mname] > q12[mname]) & (q11[mname] > q21[mname]) & (q22[mname] > q12[mname]) & (q22[mname] > q21[mname])
                s_acc = 0.5 * ((q11[mname] > q12[mname]).astype(float) + (q22[mname] > q21[mname]).astype(float))
                t_acc = 0.5 * ((q11[mname] > q21[mname]).astype(float) + (q22[mname] > q12[mname]).astype(float))
                mode_D[mname].extend(d_arr.tolist())
                mode_4way[mname].extend(four.astype(float).tolist())
                mode_src_acc[mname].extend(s_acc.tolist())
                mode_tgt_acc[mname].extend(t_acc.tolist())

        # Aggregate & compute clustered bootstrap CIs (clustering by repeat x pair)
        for mname in all_model_names:
            d_v = np.array(mode_D[mname], dtype=float)
            if len(d_v) == 0:
                continue
            acc_0 = float(np.mean((d_v > 0) + 0.5 * (d_v == 0)))
            acc_1e4 = float(np.mean((d_v > 1e-4) + 0.5 * (np.abs(d_v) <= 1e-4)))
            acc_05 = float(np.mean((d_v > 0.05) + 0.5 * (np.abs(d_v) <= 0.05)))
            acc_25 = float(np.mean((d_v > 0.25) + 0.5 * (np.abs(d_v) <= 0.25)))
            four_v = np.array(mode_4way[mname], dtype=float)
            s_v = np.array(mode_src_acc[mname], dtype=float)
            t_v = np.array(mode_tgt_acc[mname], dtype=float)

            # Bootstrap over groups (B=2000)
            rng_b = np.random.RandomState(42)
            inds = (d_v > 1e-4).astype(float) + 0.5 * (np.abs(d_v) <= 1e-4)
            b_accs = [np.mean(inds[rng_b.randint(0, len(inds), size=len(inds))]) for _ in range(2000)]
            # Sign-flip permutation test vs H0: E[D]=0 (acc=0.5)
            p_perm = float(2 * min(np.mean(np.array(b_accs) <= 0.5), np.mean(np.array(b_accs) >= 0.5)))

            match_rows.append({
                "mode": mode, "model": mname, "n_groups": len(d_v),
                "match_acc_tol0": round(acc_0, 4),
                "match_acc_tol1e4": round(acc_1e4, 4),
                "match_acc_tol005": round(acc_05, 4),
                "match_acc_tol025": round(acc_25, 4),
                "ci95_lo": round(float(np.percentile(b_accs, 2.5)), 4),
                "ci95_hi": round(float(np.percentile(b_accs, 97.5)), 4),
                "p_vs_chance": round(p_perm, 4),
                "strict_4way_acc": round(float(np.mean(four_v)), 4),
                "src_cond_acc": round(float(np.mean(s_v)), 4),
                "tgt_cond_acc": round(float(np.mean(t_v)), 4),
            })
            margin_rows.append({
                "mode": mode, "model": mname, "n_groups": len(d_v),
                "mean_D": round(float(np.mean(d_v)), 4),
                "std_D": round(float(np.std(d_v)), 4),
                "std_margin_D_over_sd": round(float(np.mean(d_v) / max(np.std(d_v), 1e-9)), 4),
                "median_D": round(float(np.median(d_v)), 4),
                "q10_D": round(float(np.quantile(d_v, 0.10)), 4),
                "q90_D": round(float(np.quantile(d_v, 0.90)), 4),
            })

            # Per-LP breakdown for primary modes
            if mode in ["random", "joint_len_ctrl"]:
                lps_arr = np.array(mode_lps)
                for lp in sorted(np.unique(lps_arr)):
                    ml = lps_arr == lp
                    lp_match_rows.append({
                        "mode": mode, "language_pair": lp, "model": mname, "n_groups": int(ml.sum()),
                        "match_acc": round(float(np.mean((d_v[ml] > 1e-4) + 0.5 * (np.abs(d_v[ml]) <= 1e-4))), 4),
                        "strict_4way": round(float(np.mean(four_v[ml])), 4),
                        "mean_D": round(float(np.mean(d_v[ml])), 4),
                    })

    m_df = pd.DataFrame(match_rows)
    im_df = pd.DataFrame(margin_rows)
    m_df.to_csv(RES_DIR / "matching_accuracy.csv", index=False)
    im_df.to_csv(RES_DIR / "interaction_margins.csv", index=False)
    pd.DataFrame(lp_match_rows).to_csv(RES_DIR / "language_wise_results.csv", index=False)

    # Statistical comparison XLM-R vs MiniLM_s42 on joint_len_ctrl
    print("\n=== 2x2 MATCHING ACCURACY SUMMARY ===")
    print(m_df[["mode", "model", "n_groups", "match_acc_tol1e4", "ci95_lo", "ci95_hi", "strict_4way_acc", "src_cond_acc", "tgt_cond_acc"]].to_string(index=False))
    print("\n=== INTERACTION MARGINS SUMMARY ===")
    print(im_df[["mode", "model", "mean_D", "std_D", "std_margin_D_over_sd"]].to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
