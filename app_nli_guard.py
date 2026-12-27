"""
CSCA-QE + Cross-Lingual NLI Contradiction Guard (Separate UI Demo — Path 1).

Does NOT modify any original research code, checkpoints, or app.py.
Pairs CSCA-QE v2.2 Exp1 (MiniLM-L12) with a lightweight multilingual NLI model
(`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, 278M) at the UI level to catch
negation reversals and semantic contradictions.
"""
import os
import re
import json
import html
import random
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
import streamlit as st

from src.tokenizer import QETokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model

st.set_page_config(page_title="CSCA-QE + NLI Guard", page_icon="🌐", layout="centered")

CKPT = "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt"
META = "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_metrics.json"
NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
DEFAULT_RELEASE_URL = (
    "https://github.com/xooxanime/CSCA-QE/releases/download/v2.2/v22_exp1_attn_focal_s42_best.pt"
)

# Common negation markers (UI-only highlight assist when NLI detects a contradiction)
SRC_NEG_WORDS = {
    "not", "no", "never", "neither", "nor", "nothing", "nobody", "nowhere", "none",
    "cannot", "cant", "can't", "dont", "don't", "didnt", "didn't", "doesnt", "doesn't",
    "isnt", "isn't", "arent", "aren't", "wasnt", "wasn't", "werent", "weren't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't", "couldnt", "couldn't",
    "haven't", "havent", "hasnt", "hasn't", "hadnt", "hadn't",
}
TGT_NEG_WORDS = {
    "नहीं", "ना", "मत", "न",                 # Hindi / Nepali
    "नाही", "नको", "नसते", "नाहीत",           # Marathi
    "இல்லை", "இல்லாமல்", "அல்ல", "வேண்டாம்",  # Tamil
    "ഇല്ല", "അല്ല", "വേണ്ട",                  # Malayalam
    "નથી", "ના", "નહીં", "નહિ",               # Gujarati
    "లేదు", "కాదు", "వద్దు",                  # Telugu
    "නැත", "නෑ", "නො",                      # Sinhala
    "ei", "mitte", "pole",                   # Estonian
} | SRC_NEG_WORDS


def _get_secret(key: str) -> str:
    val = os.environ.get(key, "")
    if not val:
        try:
            if key in st.secrets:
                val = str(st.secrets[key])
        except Exception:
            pass
    return val.strip()


def resolve_checkpoint_path() -> str:
    if os.path.exists(CKPT):
        return CKPT

    cache_path = os.path.join("/tmp", "v22_exp1_attn_focal_s42_best.pt")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 100_000_000:
        return cache_path

    hf_repo = _get_secret("CSCA_QE_HF_REPO")
    if hf_repo:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=hf_repo, filename="v22_exp1_attn_focal_s42_best.pt")

    ckpt_url = _get_secret("CSCA_QE_CKPT_URL") or DEFAULT_RELEASE_URL
    try:
        urllib.request.urlretrieve(ckpt_url, cache_path)
        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 100_000_000:
            return cache_path
    except Exception:
        if os.path.exists(cache_path):
            os.remove(cache_path)

    return ""


@st.cache_resource
def load_qe():
    ckpt_path = resolve_checkpoint_path()
    if not ckpt_path:
        return None, None, None
    tok = QETokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
    model = CSCAQEV22Model(
        use_attention_pooling=True,
        token_loss_type="focal",
        use_adaptive_consistency=False,
        use_improved_ranking=False,
        use_uncertainty=False,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    with open(META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return tok, model, meta


@st.cache_resource
def load_nli_guard():
    """Load lightweight multilingual NLI model for UI-level contradiction/negation detection."""
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        prev_hf = os.environ.pop("HF_HUB_OFFLINE", None)
        prev_tf = os.environ.pop("TRANSFORMERS_OFFLINE", None)
        try:
            nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
            nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
            nli_model.eval()
        finally:
            if prev_hf is not None:
                os.environ["HF_HUB_OFFLINE"] = prev_hf
            if prev_tf is not None:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf
        id2label = {int(k): v.lower() for k, v in nli_model.config.id2label.items()}
        contra_idx = next(k for k, v in id2label.items() if "contra" in v)
        entail_idx = next(k for k, v in id2label.items() if "entail" in v)
        return nli_tok, nli_model, entail_idx, contra_idx, ""
    except Exception as exc:
        return None, None, None, None, str(exc)


def check_nli_contradiction(nli_tok, nli_model, entail_idx: int, contra_idx: int, src: str, mt: str):
    """Bidirectional cross-lingual NLI check: returns (max_contradiction_prob, min_entailment_prob)."""
    with torch.no_grad():
        enc = nli_tok(
            [src, mt],
            [mt, src],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        probs = F.softmax(nli_model(**enc).logits, dim=-1).cpu().numpy()
    contra_prob = float(max(probs[0, contra_idx], probs[1, contra_idx]))
    entail_prob = float(min(probs[0, entail_idx], probs[1, entail_idx]))
    return contra_prob, entail_prob


def _has_src_neg(text: str) -> bool:
    toks = set(re.findall(r"[A-Za-z']+", text.lower()))
    return bool(toks & SRC_NEG_WORDS)


def _is_neg_word(word: str) -> bool:
    w = word.strip(".,!?;:\"'।()[]{}").lower()
    return w in TGT_NEG_WORDS


@st.cache_data
def load_samples():
    if os.path.exists("sample_examples.json"):
        with open("sample_examples.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_example(lp: str):
    samples = load_samples()
    if lp in samples and samples[lp]:
        item = random.choice(samples[lp])
        return item["source"], item["mt"]
    return "Hello, how are you?", "नमस्ते, आप कैसे हैं?"


def predict(tok: QETokenizer, model, meta, src: str, mt: str, lp: str):
    enc = tok.encode_pair(src, mt, wtags_str=None, language_pair=lp)
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([enc["input_ids"]], dtype=torch.long),
            attention_mask=torch.tensor([enc["attention_mask"]], dtype=torch.long),
            return_loss=False,
        )
    raw = float(out["score"].item())
    a, b = meta.get("val_affine_params", [1.0, 0.0])
    score = float(np.clip(a * raw + b, 0.0, 100.0))

    probs = F.softmax(out["token_logits"][0], dim=-1)[:, 1].cpu().numpy()

    ids = enc["input_ids"]
    sep_id = tok.tokenizer.sep_token_id
    seps = [i for i, tid in enumerate(ids) if tid == sep_id]
    t_start = seps[0] + 1 if len(seps) >= 2 else 1
    while t_start < len(ids) and ids[t_start] == sep_id:
        t_start += 1
    t_end = seps[-1] if len(seps) >= 2 else len(ids) - 1

    raw_tokens = tok.tokenizer.convert_ids_to_tokens(ids[t_start:t_end])
    raw_probs = probs[t_start:t_end]

    # Whole-word aggregation over SentencePiece subwords
    words, word_probs = [], []
    cur_text, cur_ps = "", []
    for t, p in zip(raw_tokens, raw_probs):
        starts_new = t.startswith("▁")
        piece = t.replace("▁", "")
        if starts_new and cur_ps:
            words.append(cur_text)
            word_probs.append(float(np.mean(cur_ps)))
            cur_text, cur_ps = piece, [float(p)]
        else:
            cur_text += piece
            cur_ps.append(float(p))
    if cur_ps:
        words.append(cur_text)
        word_probs.append(float(np.mean(cur_ps)))

    paired = [(w, wp) for w, wp in zip(words, word_probs) if w.strip()]
    if paired:
        words, word_probs = zip(*paired)
        words, word_probs = list(words), np.array(word_probs, dtype=float)
    else:
        words, word_probs = [], np.array([], dtype=float)

    if score >= 75:
        th = 0.60
    elif score >= 50:
        th = 0.50
    else:
        th = 0.45

    return score, words, word_probs, th


st.title("🌐 CSCA-QE Translation Checker (NLI-Guarded Demo)")
st.caption("Separate UI demo (`app_nli_guard.py`) — original `app.py`, checkpoints, and research files are untouched.")

lps = ["en-hi", "en-ta", "en-te", "en-ml", "en-mr", "en-gu", "et-en", "ne-en", "si-en"]
c1, c2 = st.columns([2, 1])
lp = c1.selectbox("Language Pair", lps)

if "src" not in st.session_state:
    st.session_state.src = "The government announced new digital infrastructure funding for rural schools."
    st.session_state.mt = "सरकार ने ग्रामीण स्कूलों के लिए नए डिजिटल बुनियादी ढांचे के वित्तपोषण की घोषणा की।"

if c2.button("Load Random Example", use_container_width=True):
    st.session_state.src, st.session_state.mt = get_example(lp)

src_text = st.text_area("Source Sentence", key="src", height=85)
mt_text = st.text_area("Translated Sentence", key="mt", height=85)
use_nli_guard = st.checkbox(
    "Enable Cross-Lingual NLI Contradiction Guard (Path 1 UI check)",
    value=True,
    help="Uses MoritzLaurer/mDeBERTa-v3-base-mnli-xnli at the UI level to catch negation reversals and semantic contradictions.",
)

if st.button("Check Quality", type="primary", use_container_width=True):
    with st.spinner("Loading CSCA-QE model and evaluating translation..."):
        tok, model, meta = load_qe()

    if model is None:
        st.warning("Model checkpoint (`v22_exp1_attn_focal_s42_best.pt`) could not be found or downloaded.")
    else:
        raw_qe_score, tokens, probs, th = predict(tok, model, meta, src_text, mt_text, lp)
        score = raw_qe_score
        nli_status = ""
        contradiction_detected = False
        contra_prob, entail_prob = None, None
        word_flags = [bool(p >= th) for p in probs]

        if use_nli_guard:
            with st.spinner("Running cross-lingual NLI contradiction check..."):
                nli_tok, nli_model, entail_idx, contra_idx, nli_err = load_nli_guard()
            if nli_model is None:
                nli_status = f"NLI guard unavailable ({nli_err[:140]}) — showing CSCA-QE only."
            else:
                contra_prob, entail_prob = check_nli_contradiction(
                    nli_tok, nli_model, entail_idx, contra_idx, src_text, mt_text
                )
                if contra_prob >= 0.50:
                    contradiction_detected = True
                    score = float(min(raw_qe_score, (1.0 - contra_prob) * 100.0))
                    th = 0.60 if score >= 75 else (0.50 if score >= 50 else 0.45)
                    word_flags = [bool(p >= th) for p in probs]
                    src_has_neg = _has_src_neg(src_text)
                    neg_hits = [i for i, w in enumerate(tokens) if _is_neg_word(w)]
                    if (not src_has_neg) and neg_hits:
                        for i in neg_hits:
                            word_flags[i] = True
                    elif not any(word_flags) and len(probs) > 0:
                        word_flags = [True] * len(probs)

        label = "Good" if score >= 75 else ("Fair" if score >= 50 else "Poor")
        if contradiction_detected:
            st.error(
                f"Semantic contradiction / negation mismatch detected by NLI guard "
                f"(contradiction: **{contra_prob*100:.1f}%**, entailment: **{entail_prob*100:.1f}%**). "
                f"Displayed score adjusted from raw CSCA-QE `{raw_qe_score:.1f}` → **`{score:.1f}`**."
            )
        elif nli_status:
            st.info(nli_status)

        m1, m2 = st.columns(2)
        if contradiction_detected:
            m1.metric("Adjusted Score (UI)", f"{score:.1f} / 100", f"{score - raw_qe_score:+.1f} vs CSCA-QE ({raw_qe_score:.1f})")
        else:
            m1.metric("Quality Score", f"{score:.1f} / 100", label)
        m2.metric("Potential Errors", f"{int(sum(word_flags))} / {len(word_flags)} words")

        badges = []
        for t, p, is_err in zip(tokens, probs, word_flags):
            txt = html.escape(t)
            bg, border = ("#FEE2E2", "#EF4444") if is_err else ("#DCFCE7", "#22C55E")
            tip = f"P(BAD)={p:.2f} | threshold={th:.2f}" + (
                " | NLI contradiction flag" if (contradiction_detected and is_err) else ""
            )
            badges.append(
                f'<span title="{tip}" '
                f'style="display:inline-block;margin:3px;padding:3px 8px;border-radius:6px;'
                f'background:{bg};border:1px solid {border};">{txt}</span>'
            )
        st.markdown("**Highlighted Translation** (Red = potential error, Green = OK):")
        st.markdown(
            "<div style='padding:10px;border:1px solid #E5E7EB;border-radius:8px;background:#FFF;'>"
            + "".join(badges)
            + "</div>",
            unsafe_allow_html=True,
        )
        nli_note = ""
        if contra_prob is not None and not contradiction_detected:
            nli_note = f" NLI check: contradiction {contra_prob*100:.1f}%, entailment {entail_prob*100:.1f}%."
        st.caption(
            f"UI-only post-processing (`v22_exp1` weights untouched). "
            f"Whole-word aggregation + sentence-coupled threshold ({th:.2f} for **{label}**).{nli_note}"
        )
