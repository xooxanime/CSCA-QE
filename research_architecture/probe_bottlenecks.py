"""
Empirical Architectural Bottleneck Probing (Zero Training).
Tests:
1. Language-ID Linear Probe on frozen v22_exp1 attention-pooled Z_ev (384-d)
2. Variance explained (R^2) of Z_ev by Language Pair vs. DA quality
3. Source-Ablation / Source-Shuffling Test on 300 challenge samples using v22_exp1_attn_focal_s42_best.pt
4. Difficulty Axis (axis_a1..a4) stratification on matched 2,500 challenge slice
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model
from torch.utils.data import DataLoader

def main():
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    reps = np.load("experiments/csca_qe_c2/representations/reps_s42.npz", allow_pickle=True)
    Z_ev, lp_ev, da_ev, uid_ev = reps["Z_ev"], reps["lp_ev"], reps["da_ev"], reps["uid_ev"]

    # 1. Language-ID Probe on Z_ev
    clf = LogisticRegression(max_iter=500, random_state=42)
    lp_acc = cross_val_score(clf, Z_ev, lp_ev, cv=5, scoring="accuracy")
    print(f"1. Language-ID 5-fold Linear Probe Accuracy on Z_ev (9 classes): {lp_acc.mean():.4f} +/- {lp_acc.std():.4f}")

    # Binary Seen (en-X) vs Unseen (X-en) Probe
    is_seen = np.array([1 if lp.startswith("en-") else 0 for lp in lp_ev])
    seen_acc = cross_val_score(clf, Z_ev, is_seen, cv=5, scoring="accuracy")
    print(f"   Seen(en-X) vs Unseen(X-en) Linear Probe Accuracy: {seen_acc.mean():.4f}")

    # 2. How much of Z_ev variance is explained by LP one-hot vs DA?
    lp_dummies = pd.get_dummies(lp_ev).values.astype(float)
    reg_lp = Ridge(alpha=1.0).fit(lp_dummies, Z_ev)
    z_hat_lp = reg_lp.predict(lp_dummies)
    r2_lp = 1.0 - np.sum((Z_ev - z_hat_lp)**2) / np.sum((Z_ev - Z_ev.mean(axis=0))**2)
    print(f"2. Fraction of Z_ev total variance explained by Language-Pair ID alone: {r2_lp:.4f}")

    valid = ~np.isnan(da_ev)
    da_norm = ((da_ev[valid] - da_ev[valid].mean()) / da_ev[valid].std()).reshape(-1, 1)
    reg_da = Ridge(alpha=1.0).fit(da_norm, Z_ev[valid])
    z_hat_da = reg_da.predict(da_norm)
    r2_da = 1.0 - np.sum((Z_ev[valid] - z_hat_da)**2) / np.sum((Z_ev[valid] - Z_ev[valid].mean(axis=0))**2)
    print(f"   Fraction of Z_ev total variance explained by Human DA alone:       {r2_da:.4f}")

    # 3. Source-Ablation Test on 300 samples (150 en-X, 150 X-en)
    ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
    df_ch = pd.read_parquet("data/processed/challenge.parquet")
    df_eval = df_ch[df_ch["uid"].isin(set(ref["uid"]))].set_index("uid").loc[ref["uid"]].reset_index()

    # Load v22_exp1 predictions for axis stratification
    df_p = pd.read_csv("experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv")
    df_m = pd.merge(df_eval[["uid", "language_pair", "da_mean", "axis_a1", "axis_a2", "axis_a3", "axis_a4"]], df_p[["uid", "da_pred"]], on="uid")
    print("\n3. Performance by Challenge Difficulty Axis (v22_exp1_s42):")
    for ax in ["axis_a1", "axis_a2", "axis_a3", "axis_a4"]:
        sub = df_m[df_m[ax] == True].dropna(subset=["da_mean", "da_pred"])
        if len(sub) > 5:
            r_ax = stats.pearsonr(sub["da_mean"], sub["da_pred"])[0]
            mae_ax = np.mean(np.abs(sub["da_mean"] - sub["da_pred"]))
            print(f"   {ax}: n={len(sub)}, da_mean={sub['da_mean'].mean():.2f}, pred_mean={sub['da_pred'].mean():.2f}, r={r_ax:.4f}, MAE={mae_ax:.2f}")

    # Source-shuffling test using frozen model
    sub_df = df_eval.dropna(subset=["da_mean"]).sample(n=300, random_state=42).reset_index(drop=True)
    sub_shuf = sub_df.copy()
    sub_shuf["source"] = sub_df["source"].sample(frac=1.0, random_state=99).values  # mismatched source!
    sub_empty = sub_df.copy()
    sub_empty["source"] = ""  # target-only!

    model = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=False, use_improved_ranking=False, use_uncertainty=False)
    model.load_state_dict(torch.load("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt", map_location="cpu"))
    model.eval()
    qe_tok = QETokenizer(max_length=128)
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)

    def _pred(df_in):
        loader = DataLoader(QEDataset(df_in, qe_tok, is_train=False), batch_size=64, shuffle=False, collate_fn=collator)
        preds = []
        with torch.no_grad():
            for b in loader:
                preds.append(model(b["input_ids"], b["attention_mask"], return_loss=False)["score"].numpy())
        return np.concatenate(preds)

    p_orig = _pred(sub_df)
    p_shuf = _pred(sub_shuf)
    p_empty = _pred(sub_empty)
    yt = sub_df["da_mean"].values
    print("\n4. Source-Necessity / Partial-Input Bias Probe (n=300):")
    print(f"   Original (src, mt):    mean={p_orig.mean():.2f}, r(yt, pred)={stats.pearsonr(yt, p_orig)[0]:.4f}")
    print(f"   Shuffled (foil, mt):   mean={p_shuf.mean():.2f}, r(yt, pred)={stats.pearsonr(yt, p_shuf)[0]:.4f}, r(orig, shuf)={stats.pearsonr(p_orig, p_shuf)[0]:.4f}, mean|orig-shuf|={np.mean(np.abs(p_orig-p_shuf)):.2f}")
    print(f"   Target-Only ('', mt):  mean={p_empty.mean():.2f}, r(yt, pred)={stats.pearsonr(yt, p_empty)[0]:.4f}, r(orig, empty)={stats.pearsonr(p_orig, p_empty)[0]:.4f}")

if __name__ == "__main__":
    main()
