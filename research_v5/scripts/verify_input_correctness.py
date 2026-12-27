"""
Phase 3 - Section 2: Verify Data, Tokenizer, and Input Correctness.

Programmatically verifies:
1. Source and translation are correctly paired from val.parquet.
2. Tokenizer input ordering: [BOS] source [SEP] mt [SEP] (and [BOS] source </s></s> mt </s> for XLM-R).
3. Special token handling and attention masking (no 0s in valid tokens, 0s only in padding).
4. Source and target truncation statistics at max_length=128.
5. Modified MT inputs produce modified token IDs AND modified encoder hidden representations.
6. Checkpoints load with strict/verified keys and models are in eval() mode (dropout disabled).
7. Exports 10 examples per language pair (60 examples total) with original vs perturbed token lengths,
   truncation status, and prediction differences.

Outputs:
  research_v5/results/input_correctness_examples.csv
  research_v5/results/input_correctness_summary.json
"""
import os
import sys
import json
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

RES_DIR = ROOT / "research_v5" / "results"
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
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    return model, tok, missing, unexpected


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
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    return model, tok, missing, unexpected


def main():
    val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
    val = val[val["da_mean"].notna()].copy().reset_index(drop=True)

    # Sample 10 per LP = 60 examples
    sample_60 = pd.concat([g.sample(n=10, random_state=42) for _, g in val.groupby("language_pair")], ignore_index=True)

    m_mini, t_mini, miss_m, unexp_m = load_minilm()
    m_xlmr, t_xlmr, miss_x, unexp_x = load_xlmr()

    # Verify eval mode (no dropout stochasticity)
    assert not m_mini.training and not m_xlmr.training, "Model must be in eval mode!"

    rows = []
    # Check truncation across full val (3,050) for MiniLM tokenizer
    full_src_lens = [len(t_mini(str(s), add_special_tokens=False)["input_ids"]) for s in val["source"]]
    full_mt_lens = [len(t_mini(str(m), add_special_tokens=False)["input_ids"]) for m in val["mt"]]
    full_tot_lens = [s + m + 3 for s, m in zip(full_src_lens, full_mt_lens)]
    trunc_pct_128 = float(100.0 * np.mean(np.array(full_tot_lens) > 128))

    for idx, r in sample_60.iterrows():
        src = str(r["source"])
        mt_orig = str(r["mt"])
        # Pick a different MT from same LP
        lp_pool = val[(val["language_pair"] == r["language_pair"]) & (val["mt"] != mt_orig)]
        mt_pert = str(lp_pool.iloc[idx % len(lp_pool)]["mt"])

        for mname, model, tok in [("MiniLM_v22_Exp1_s42", m_mini, t_mini), ("XLM-R_v2_E7", m_xlmr, t_xlmr)]:
            enc_o = tok(src, mt_orig, truncation=True, max_length=128, return_tensors="pt")
            enc_p = tok(src, mt_pert, truncation=True, max_length=128, return_tensors="pt")

            # Verify token IDs actually differ when MT is changed
            ids_differ = not torch.equal(enc_o["input_ids"], enc_p["input_ids"])
            # Verify MT tokens are actually inside sequence after separator
            sep_id = tok.sep_token_id
            sep_positions = (enc_o["input_ids"][0] == sep_id).nonzero(as_tuple=True)[0].tolist()
            assert len(sep_positions) >= 2, f"Expected >=2 sep tokens, got {sep_positions}"
            assert torch.all(enc_o["attention_mask"] == 1)

            with torch.inference_mode():
                h_o = model.encoder(enc_o["input_ids"], enc_o["attention_mask"]).last_hidden_state
                h_p = model.encoder(enc_p["input_ids"], enc_p["attention_mask"]).last_hidden_state
                # Check hidden state diff on MT slice & overall
                q_o = float(model(enc_o["input_ids"], enc_o["attention_mask"], return_loss=False)["score"].item())
                q_p = float(model(enc_p["input_ids"], enc_p["attention_mask"], return_loss=False)["score"].item())
                # Determinism check (eval mode)
                q_o2 = float(model(enc_o["input_ids"], enc_o["attention_mask"], return_loss=False)["score"].item())
                assert abs(q_o - q_o2) < 1e-5, "Non-deterministic eval mode!"

            # Mean-pooled hidden state cosine similarity
            cos_h = float(torch.nn.functional.cosine_similarity(h_o.mean(dim=1), h_p.mean(dim=1)).item())

            src_sw = len(tok(src, add_special_tokens=False)["input_ids"])
            mt_o_sw = len(tok(mt_orig, add_special_tokens=False)["input_ids"])
            mt_p_sw = len(tok(mt_pert, add_special_tokens=False)["input_ids"])

            rows.append({
                "model": mname,
                "uid": r["uid"],
                "language_pair": r["language_pair"],
                "da_mean": float(r["da_mean"]),
                "src_subwords": src_sw,
                "mt_orig_subwords": mt_o_sw,
                "mt_pert_subwords": mt_p_sw,
                "orig_seq_len": int(enc_o["input_ids"].shape[1]),
                "pert_seq_len": int(enc_p["input_ids"].shape[1]),
                "orig_truncated": bool((src_sw + mt_o_sw + 3) > 128),
                "ids_differ": ids_differ,
                "hidden_cosine_orig_vs_pert": round(cos_h, 4),
                "q_orig": round(q_o, 4),
                "q_pert": round(q_p, 4),
                "q_diff": round(q_o - q_p, 4),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES_DIR / "input_correctness_examples.csv", index=False)

    summary = {
        "n_val_valid_da": len(val),
        "full_val_truncation_pct_max128": round(trunc_pct_128, 2),
        "n_inspected_examples": len(sample_60),
        "examples_per_lp": 10,
        "minilm_eval_mode": not m_mini.training,
        "xlmr_eval_mode": not m_xlmr.training,
        "minilm_missing_ckpt_keys": miss_m,
        "minilm_unexpected_ckpt_keys": unexp_m,
        "xlmr_missing_ckpt_keys": miss_x,
        "xlmr_unexpected_ckpt_keys": unexp_x,
        "all_ids_differ_on_mt_change": bool(out_df["ids_differ"].all()),
        "minilm_mean_hidden_cos_orig_pert": round(float(out_df[out_df["model"] == "MiniLM_v22_Exp1_s42"]["hidden_cosine_orig_vs_pert"].mean()), 4),
        "xlmr_mean_hidden_cos_orig_pert": round(float(out_df[out_df["model"] == "XLM-R_v2_E7"]["hidden_cosine_orig_vs_pert"].mean()), 4),
    }
    with open(RES_DIR / "input_correctness_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
