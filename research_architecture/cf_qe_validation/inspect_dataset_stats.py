import pandas as pd
import numpy as np
import torch
from scipy import stats
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[2])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.tokenizer import QETokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model
from research_architecture.cf_qe_validation.run_source_ablation import build_conditions, run_hf_model

ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
df_ch = pd.read_parquet("data/processed/challenge.parquet")
df_full = df_ch[df_ch["uid"].isin(set(ref["uid"]))].set_index("uid").loc[ref["uid"]].reset_index()
df_full_valid = df_full.dropna(subset=["da_mean"]).reset_index(drop=True)
df_probe300 = df_full_valid.sample(n=300, random_state=42).reset_index(drop=True)

print(f"Total ref uids: {len(df_full)}, Valid (non-NaN da_mean): {len(df_full_valid)}, Missing/NaN da_mean: {len(df_full) - len(df_full_valid)}")

for name, df in [("Full2443", df_full_valid), ("Probe300", df_probe300)]:
    print(f"\n=== {name} (N={len(df)}) LP & DA STATS ===")
    grp = df.groupby("language_pair").agg(
        N=("da_mean", "count"),
        DA_mean=("da_mean", "mean"),
        DA_std=("da_mean", "std"),
        DA_min=("da_mean", "min"),
        DA_max=("da_mean", "max"),
    )
    print(grp.round(2).to_string())
    en_x = df[df["language_pair"].str.startswith("en-")]
    x_en = df[~df["language_pair"].str.startswith("en-")]
    print(f"Overall DA: mean={df['da_mean'].mean():.2f}, std={df['da_mean'].std():.2f}, median={df['da_mean'].median():.2f}, IQR=({df['da_mean'].quantile(0.25):.2f}, {df['da_mean'].quantile(0.75):.2f})")
    print(f"Seen (en-X) N={len(en_x)}: DA mean={en_x['da_mean'].mean():.2f}, std={en_x['da_mean'].std():.2f}")
    print(f"Unseen (X-en) N={len(x_en)}: DA mean={x_en['da_mean'].mean():.2f}, std={x_en['da_mean'].std():.2f}")

# Token lengths & truncation rates for MiniLM and XLM-R
tok_minilm = QETokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
tok_xlmr = QETokenizer("xlm-roberta-base", max_length=128)

for tname, tok in [("MiniLM-L12", tok_minilm), ("XLM-R-Base", tok_xlmr)]:
    s_len = np.array([len(tok.tokenizer(str(s), add_special_tokens=False)["input_ids"]) for s in df_full_valid["source"]])
    m_len = np.array([len(tok.tokenizer(str(m), add_special_tokens=False)["input_ids"]) for m in df_full_valid["mt"]])
    tot = s_len + m_len + 3
    print(f"\n[{tname} Full2443] src_toks={s_len.mean():.1f} (max={s_len.max()}), mt_toks={m_len.mean():.1f} (max={m_len.max()}), total={tot.mean():.1f}, trunc@128={np.mean(tot > 128):.4f} ({np.sum(tot > 128)}/{len(tot)}), trunc@512={np.mean(tot > 512):.4f}")

# Truncation & DA-range & outlier check on MiniLM_v22_s42 Full2443
m_minilm = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=False, use_improved_ranking=False, use_uncertainty=False)
m_minilm.load_state_dict(torch.load("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt", map_location="cpu"))
m_minilm.eval()
conds = build_conditions(df_full_valid, tok_minilm.tokenizer.mask_token or "<mask>")
yp_orig = run_hf_model(m_minilm, tok_minilm, conds["Original"])
yp_tgt = run_hf_model(m_minilm, tok_minilm, conds["Target_Only"])
yt = df_full_valid["da_mean"].values

s_len = np.array([len(tok_minilm.tokenizer(str(s), add_special_tokens=False)["input_ids"]) for s in df_full_valid["source"]])
m_len = np.array([len(tok_minilm.tokenizer(str(m), add_special_tokens=False)["input_ids"]) for m in df_full_valid["mt"]])
non_trunc = (s_len + m_len + 3) <= 128
print(f"\n[MiniLM_v22_s42 Non-truncated N={non_trunc.sum()}] Orig r={stats.pearsonr(yt[non_trunc], yp_orig[non_trunc])[0]:.4f}, TgtOnly r={stats.pearsonr(yt[non_trunc], yp_tgt[non_trunc])[0]:.4f}")
print(f"[MiniLM_v22_s42 Truncated N={(~non_trunc).sum()}] Orig r={stats.pearsonr(yt[~non_trunc], yp_orig[~non_trunc])[0]:.4f}, TgtOnly r={stats.pearsonr(yt[~non_trunc], yp_tgt[~non_trunc])[0]:.4f}")

# DA score ranges
for label, mask in [("Low DA (<50)", yt < 50), ("Mid DA (50-80)", (yt >= 50) & (yt < 80)), ("High DA (>=80)", yt >= 80)]:
    print(f"[{label} N={mask.sum()}] Orig r={stats.pearsonr(yt[mask], yp_orig[mask])[0]:.4f}, TgtOnly r={stats.pearsonr(yt[mask], yp_tgt[mask])[0]:.4f}, Orig MAE={np.mean(np.abs(yt[mask]-yp_orig[mask])):.2f}, TgtOnly MAE={np.mean(np.abs(yt[mask]-yp_tgt[mask])):.2f}")

# Outlier sensitivity (trim top/bottom 5% of |yp_orig - yp_tgt| and |yt - yp_orig|)
diff = np.abs(yp_orig - yp_tgt)
keep95 = diff <= np.percentile(diff, 95)
print(f"[Trim top 5% prediction shifts N={keep95.sum()}] Orig r={stats.pearsonr(yt[keep95], yp_orig[keep95])[0]:.4f}, TgtOnly r={stats.pearsonr(yt[keep95], yp_tgt[keep95])[0]:.4f}")
