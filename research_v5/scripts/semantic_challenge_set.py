"""
Phase 3 - Section 6: Controlled Exploratory Semantic Challenge Set.

Constructs meaning-changing AND meaning-preserving transformations from val.parquet
(150 candidate rows across 6 LPs) and scores them with MiniLM v2.2 Exp1 s42 and XLM-R E7.
All synthetic transformations are explicitly marked `UNVERIFIED_SYNTHETIC` and exported
alongside a bilingual human review template.

Outputs:
  research_v5/challenge/semantic_challenge_candidates.csv
  research_v5/challenge/human_review_template.csv
  research_v5/results/semantic_challenge_summary.csv
"""
import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.csca_qe_v22.src.model_v22 import (
    CSCAQEV22Model, LightweightAttentionPooling, HeteroscedasticSentenceHead, TokenErrorHead,
)
from experiments.csca_qe_v2.src.model_v2 import (
    CSCAQEV2Model, HeteroscedasticRegressionHead, TokenClassificationHeadV2,
)

CHAL_DIR = ROOT / "research_v5" / "challenge"
RES_DIR = ROOT / "research_v5" / "results"
CHAL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MINILM_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")
XLMR_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "xlmr_tok")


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


def load_xlmr():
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


def score_batch(model, tok, srcs, mts):
    scores = np.zeros(len(srcs), dtype=float)
    with torch.inference_mode():
        for i in range(0, len(srcs), 64):
            enc = tok(srcs[i:i + 64], mts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
            scores[i:i + 64] = model(enc["input_ids"], enc["attention_mask"], return_loss=False)["score"].numpy()
    return scores


def main():
    val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
    hq = val[(val["da_mean"].notna()) & (val["da_mean"] >= 70.0)].copy().reset_index(drop=True)
    rng = np.random.RandomState(42)

    candidates = []
    neg_particles = {
        "en-hi": ("नहीं", "हैं"), "en-mr": ("नाही", "आहे"), "en-ta": ("இல்லை", "உள்ளது"),
        "en-ml": ("ഇല്ല", "ആണ്"), "en-gu": ("નથી", "છે"), "en-te": ("లేదు", "ఉంది"),
    }

    for lp, grp in hq.groupby("language_pair"):
        grp = grp.reset_index(drop=True)
        # 1. Incorrect numbers (up to 15 per LP)
        num_rows = grp[grp["mt"].astype(str).str.contains(r"\d+", regex=True)].head(15)
        for _, r in num_rows.iterrows():
            mt = str(r["mt"])
            mod = re.sub(r"\d+", lambda m: str(int(m.group(0)) + 23), mt, count=1)
            candidates.append((r["source"], mt, mod, lp, "incorrect_number", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

        # 2. Named entity substitution (Latin tokens where available, up to 15 per LP)
        lat_rows = grp[grp["mt"].astype(str).str.contains(r"\b[A-Z][a-z]{2,}\b", regex=True)].head(15)
        for _, r in lat_rows.iterrows():
            mt = str(r["mt"])
            w = re.findall(r"\b[A-Z][a-z]{2,}\b", mt)[0]
            swap = "Madrid" if w != "Madrid" else "Tokyo"
            candidates.append((r["source"], mt, mt.replace(w, swap, 1), lp, "entity_substitution", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

        # Sample 20 rows per LP for remaining transformations
        s20 = grp.sample(n=min(20, len(grp)), random_state=42).reset_index(drop=True)
        neg_w, pos_w = neg_particles[lp]
        for i, r in s20.iterrows():
            src = str(r["source"])
            mt = str(r["mt"])
            words = mt.split()
            if len(words) < 4:
                continue
            # 3. Negation reversal
            if neg_w in mt:
                mod_neg = mt.replace(neg_w, pos_w, 1)
            else:
                mod_neg = " ".join(words[:-1] + [neg_w, words[-1]])
            candidates.append((src, mt, mod_neg, lp, "negation_reversal", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

            # 4. Semantic mismatch (length-matched different MT from same LP)
            cands_mm = grp[(grp["source"] != src) & (grp["mt"] != mt)]
            best_j = (cands_mm["mt"].str.split().str.len() - len(words)).abs().idxmin()
            candidates.append((src, mt, str(cands_mm.loc[best_j, "mt"]), lp, "semantic_mismatch_len_matched", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

            # 5. Word omission (drop middle content word)
            mid = len(words) // 2
            candidates.append((src, mt, " ".join(words[:mid] + words[mid + 1:]), lp, "word_omission", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

            # 6. Word repetition (duplicate middle word)
            candidates.append((src, mt, " ".join(words[:mid] + [words[mid], words[mid]] + words[mid + 1:]), lp, "word_repetition", "meaning_changing", "UNVERIFIED_SYNTHETIC"))

            # 7. Meaning-preserving punctuation change
            mod_punc = mt[:-1] if mt.endswith((".", "।", "!", "?")) else (mt + ".")
            candidates.append((src, mt, mod_punc, lp, "punctuation_variation", "meaning_preserving", "UNVERIFIED_SYNTHETIC"))

            # 8. Benign formatting variation (double space / trim)
            mod_fmt = "  ".join(words)
            candidates.append((src, mt, mod_fmt, lp, "benign_formatting", "meaning_preserving", "UNVERIFIED_SYNTHETIC"))

    cdf = pd.DataFrame(candidates, columns=["source", "original_mt", "modified_mt", "language_pair", "transformation", "category", "verification_status"])
    cdf["original_length"] = cdf["original_mt"].str.split().str.len()
    cdf["modified_length"] = cdf["modified_mt"].str.split().str.len()
    cdf["length_difference"] = cdf["modified_length"] - cdf["original_length"]

    print(f"Scoring {len(cdf)} challenge candidates with MiniLM s42 and XLM-R E7...")
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    m_mini, t_mini = load_minilm()
    m_xlmr, t_xlmr = load_xlmr()

    srcs = cdf["source"].tolist()
    origs = cdf["original_mt"].tolist()
    mods = cdf["modified_mt"].tolist()

    cdf["original_score"] = score_batch(m_mini, t_mini, srcs, origs)
    cdf["modified_score"] = score_batch(m_mini, t_mini, srcs, mods)
    cdf["score_difference"] = cdf["original_score"] - cdf["modified_score"]

    cdf["xlmr_original_score"] = score_batch(m_xlmr, t_xlmr, srcs, origs)
    cdf["xlmr_modified_score"] = score_batch(m_xlmr, t_xlmr, srcs, mods)
    cdf["xlmr_score_difference"] = cdf["xlmr_original_score"] - cdf["xlmr_modified_score"]

    cdf.to_csv(CHAL_DIR / "semantic_challenge_candidates.csv", index=False)

    # Manual bilingual review template (60 stratified rows)
    rev = pd.concat([g.sample(n=min(10, len(g)), random_state=42) for _, g in cdf.groupby("language_pair")], ignore_index=True)
    rev_out = rev[["language_pair", "transformation", "category", "source", "original_mt", "modified_mt", "verification_status"]].copy()
    rev_out["annotator_is_valid_transformation"] = ""
    rev_out["annotator_notes"] = ""
    rev_out.to_csv(CHAL_DIR / "human_review_template.csv", index=False)

    # Summary table
    sum_rows = []
    for (cat, tr), grp in cdf.groupby(["category", "transformation"]):
        sum_rows.append({
            "category": cat, "transformation": tr, "n": len(grp),
            "mean_len_diff": round(float(grp["length_difference"].mean()), 2),
            "minilm_mean_diff": round(float(grp["score_difference"].mean()), 3),
            "minilm_pct_orig_gt_mod": round(float(100.0 * (grp["score_difference"] > 0).mean()), 1),
            "xlmr_mean_diff": round(float(grp["xlmr_score_difference"].mean()), 3),
            "xlmr_pct_orig_gt_mod": round(float(100.0 * (grp["xlmr_score_difference"] > 0).mean()), 1),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(RES_DIR / "semantic_challenge_summary.csv", index=False)
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
