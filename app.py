"""
CSCA-QE: Simple Single-Page Streamlit UI for Translation Quality Estimation.
Works locally (using local checkpoint) and on Streamlit Cloud / HF Spaces.
"""
import os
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

st.set_page_config(page_title="CSCA-QE", page_icon="🌐", layout="centered")

CKPT = "experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt"
META = "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_metrics.json"
DEFAULT_RELEASE_URL = (
    "https://github.com/xooxanime/CSCA-QE/releases/download/v2.2/v22_exp1_attn_focal_s42_best.pt"
)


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

    temp = float(meta.get("val_token_temperature", 1.0))
    th = float(meta.get("val_optimal_threshold", 0.25))
    probs = F.softmax(out["token_logits"][0] / temp, dim=-1)[:, 1].cpu().numpy()

    ids = enc["input_ids"]
    sep_id = tok.tokenizer.sep_token_id
    seps = [i for i, tid in enumerate(ids) if tid == sep_id]
    t_start = seps[0] + 1 if len(seps) >= 2 else 1
    while t_start < len(ids) and ids[t_start] == sep_id:
        t_start += 1
    t_end = seps[-1] if len(seps) >= 2 else len(ids) - 1

    tokens = tok.tokenizer.convert_ids_to_tokens(ids[t_start:t_end])
    return score, tokens, probs[t_start:t_end], th


st.title("🌐 CSCA-QE Translation Checker")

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

if st.button("Check Quality", type="primary", use_container_width=True):
    with st.spinner("Loading model and evaluating translation..."):
        tok, model, meta = load_qe()

    if model is None:
        st.warning(
            "Model checkpoint (`v22_exp1_attn_focal_s42_best.pt`, 449.5 MB) is not hosted yet.\n\n"
            "**Quick 1-minute fix (free):**\n"
            "1. Go to https://github.com/xooxanime/CSCA-QE/releases/new\n"
            "2. Set Tag = `v2.2`, attach `experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt`, and click **Publish release**.\n"
            "3. Refresh this app — it will automatically download the weights!"
        )
    else:
        score, tokens, probs, th = predict(tok, model, meta, src_text, mt_text, lp)

        label = "Good" if score >= 75 else ("Fair" if score >= 50 else "Poor")
        m1, m2 = st.columns(2)
        m1.metric("Quality Score", f"{score:.1f} / 100", label)
        m2.metric("Potential Errors", f"{int(np.sum(probs >= th))} / {len(probs)} tokens")

        badges = []
        for t, p in zip(tokens, probs):
            txt = html.escape(t.replace("▁", " ").strip() or t)
            bg, border = ("#FEE2E2", "#EF4444") if p >= th else ("#DCFCE7", "#22C55E")
            badges.append(
                f'<span style="display:inline-block;margin:3px;padding:3px 8px;border-radius:6px;'
                f'background:{bg};border:1px solid {border};">{txt}</span>'
            )
        st.markdown("**Highlighted Translation** (Red = potential error, Green = OK):")
        st.markdown("<div style='padding:10px;border:1px solid #E5E7EB;border-radius:8px;background:#FFF;'>" + "".join(badges) + "</div>", unsafe_allow_html=True)
