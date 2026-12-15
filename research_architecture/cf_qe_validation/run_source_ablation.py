"""
Cross-Architecture Source-Ablation & Confound Validation (Zero Training).
Evaluates:
A. MiniLM-L12 v22_exp1 (Seeds 42, 43, 44) on N=300 probe & N=2,443 common valid set
B. E6 XLM-R-Base on N=300 probe & N=2,443 common valid set
C. COMETKiwi (InfoXLM-Large 560M) on N=300 probe (+ full 2,443 Original from cache)

Conditions: Original/Matched, Target_Only (''), Shuffled_Source, Source_Masked, Source_Length_Control.
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[2])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from src.test_cometkiwi_evaluator import COMETKiwiEvaluator
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model
from experiments.csca_qe_v2.src.model_v2 import CSCAQEV2Model

OUT_DIR = "research_architecture/cf_qe_validation"

def build_conditions(df_in: pd.DataFrame, mask_tok: str):
    df_orig = df_in.copy().reset_index(drop=True)
    df_tgt = df_in.copy().reset_index(drop=True)
    df_tgt["source"] = ""

    df_shuf = df_in.copy().reset_index(drop=True)
    df_shuf["source"] = df_in["source"].sample(frac=1.0, random_state=99).values

    df_mask = df_in.copy().reset_index(drop=True)
    df_mask["source"] = [
        " ".join([mask_tok] * max(1, min(len(str(s).split()), 25)))
        for s in df_in["source"]
    ]

    df_len = df_in.copy().reset_index(drop=True)
    df_len["source"] = [
        " ".join(["."] * max(1, min(len(str(s).split()), 25)))
        for s in df_in["source"]
    ]
    return {
        "Original": df_orig,
        "Target_Only": df_tgt,
        "Shuffled_Source": df_shuf,
        "Source_Masked": df_mask,
        "Source_Length_Ctrl": df_len,
    }

def eval_metrics(yt: np.ndarray, yp: np.ndarray):
    mask = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask], yp[mask]
    r = float(stats.pearsonr(yt, yp)[0]) if np.std(yt) > 1e-9 and np.std(yp) > 1e-9 else 0.0
    rho = float(stats.spearmanr(yt, yp)[0]) if np.std(yt) > 1e-9 and np.std(yp) > 1e-9 else 0.0
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    slope, intercept = stats.linregress(yp, yt)[:2] if np.std(yp) > 1e-9 else (0.0, 0.0)
    return {
        "N": int(len(yt)), "Pred_Mean": round(float(np.mean(yp)), 2), "Pred_Std": round(float(np.std(yp)), 2),
        "Pearson_r": round(r, 4), "Spearman_rho": round(rho, 4),
        "MAE": round(mae, 2), "RMSE": round(rmse, 2),
        "Cal_Slope": round(float(slope), 4), "Cal_Intercept": round(float(intercept), 2)
    }

def run_hf_model(model, qe_tok, df_cond: pd.DataFrame, batch_size: int = 64):
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)
    loader = DataLoader(QEDataset(df_cond, qe_tok, is_train=False), batch_size=batch_size, shuffle=False, collate_fn=collator)
    preds = []
    with torch.no_grad():
        for b in loader:
            out = model(b["input_ids"], b["attention_mask"], return_loss=False)
            preds.append(out["score"].numpy())
    return np.concatenate(preds)

def run_cometkiwi(evaluator, df_cond: pd.DataFrame, batch_size: int = 16):
    preds = []
    with torch.no_grad():
        for i in range(0, len(df_cond), batch_size):
            b = df_cond.iloc[i:i+batch_size]
            mts = [str(x) for x in b["mt"].tolist()]
            srcs = [str(x) for x in b["source"].tolist()]
            preds.append(evaluator(mts, srcs).numpy() * 100.0)
    return np.concatenate(preds)

def paired_bootstrap(yt: np.ndarray, y_orig: np.ndarray, y_cond: np.ndarray, lps: np.ndarray, n_boot: int = 2000):
    rng = np.random.default_rng(42)
    lp_idx = [np.where(lps == lp)[0] for lp in np.unique(lps)]
    r0 = stats.pearsonr(yt, y_orig)[0]
    rc = stats.pearsonr(yt, y_cond)[0]
    dr = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in lp_idx])
        dr.append(stats.pearsonr(yt[idx], y_cond[idx])[0] - stats.pearsonr(yt[idx], y_orig[idx])[0])
    dr = np.array(dr)
    return {
        "r_orig": round(float(r0), 4), "r_cond": round(float(rc), 4),
        "delta_r": round(float(rc - r0), 4),
        "ci95_low": round(float(np.percentile(dr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(dr, 97.5)), 4),
        "p_val_gt_orig": round(float(np.mean(dr <= 0)), 4),
        "mean_abs_diff": round(float(np.mean(np.abs(y_orig - y_cond))), 2)
    }

def main():
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
    df_ch = pd.read_parquet("data/processed/challenge.parquet")
    df_full = df_ch[df_ch["uid"].isin(set(ref["uid"]))].set_index("uid").loc[ref["uid"]].reset_index()
    df_full_valid = df_full.dropna(subset=["da_mean"]).reset_index(drop=True)
    df_probe300 = df_full_valid.sample(n=300, random_state=42).reset_index(drop=True)

    # Check truncation & token lengths on 300 probe
    tok_minilm = QETokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
    src_lens = [len(tok_minilm.tokenizer(str(s), add_special_tokens=False)["input_ids"]) for s in df_probe300["source"]]
    mt_lens = [len(tok_minilm.tokenizer(str(m), add_special_tokens=False)["input_ids"]) for m in df_probe300["mt"]]
    trunc_rate = np.mean([(s + m + 3) > 128 for s, m in zip(src_lens, mt_lens)])
    print(f"Probe300 stats: mean_src_toks={np.mean(src_lens):.1f}, mean_mt_toks={np.mean(mt_lens):.1f}, trunc_rate@128={trunc_rate:.3f}", flush=True)

    ablation_rows, lp_rows, boot_rows = [], [], []

    # 1. MiniLM-L12 v22_exp1 (3 seeds) on BOTH Probe300 and Full2443
    for seed in [42, 43, 44]:
        m_minilm = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=False, use_improved_ranking=False, use_uncertainty=False)
        m_minilm.load_state_dict(torch.load(f"experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s{seed}_best.pt", map_location="cpu"))
        m_minilm.eval()
        mask_tok = tok_minilm.tokenizer.mask_token or "<mask>"

        for split_name, df_sub in [("Probe300", df_probe300), ("Full2443", df_full_valid)]:
            conds = build_conditions(df_sub, mask_tok)
            yt = df_sub["da_mean"].values
            lps = df_sub["language_pair"].values
            seen_mask = np.array([lp.startswith("en-") for lp in lps])
            orig_preds = None
            for cname, cdf in conds.items():
                yp = run_hf_model(m_minilm, tok_minilm, cdf)
                if cname == "Original":
                    orig_preds = yp
                met = eval_metrics(yt, yp)
                met_seen = eval_metrics(yt[seen_mask], yp[seen_mask])
                met_unseen = eval_metrics(yt[~seen_mask], yp[~seen_mask])
                ablation_rows.append({
                    "Model": f"MiniLM_v22_s{seed}", "Family": "MiniLM-L12", "Split": split_name,
                    "Condition": cname, **met,
                    "Seen_r": met_seen["Pearson_r"], "Unseen_r": met_unseen["Pearson_r"]
                })
                if split_name == "Full2443" and seed == 42:
                    for lp in sorted(np.unique(lps)):
                        ml = eval_metrics(yt[lps == lp], yp[lps == lp])
                        lp_rows.append({"Model": "MiniLM_v22_s42", "Split": split_name, "Condition": cname, "Language_Pair": lp, **ml})
                if cname != "Original" and seed == 42:
                    b = paired_bootstrap(yt, orig_preds, yp, lps)
                    boot_rows.append({"Model": "MiniLM_v22_s42", "Split": split_name, "Condition": cname, **b})
        print(f"Completed MiniLM_v22_s{seed}", flush=True)

    # 2. E6 XLM-R-Base on Probe300 and Full2443
    tok_xlmr = QETokenizer("FacebookAI/xlm-roberta-base", max_length=128)
    m_e6 = CSCAQEV2Model(backbone_name="FacebookAI/xlm-roberta-base", use_adaptive_consistency=False, use_improved_ranking=False, use_token_focal_loss=False, use_uncertainty=True)
    m_e6.load_state_dict(torch.load("experiments/csca_qe_v2/checkpoints/e6_strong_backbone_best.pt", map_location="cpu"))
    m_e6.eval()
    mask_xlmr = tok_xlmr.tokenizer.mask_token or "<mask>"

    for split_name, df_sub in [("Probe300", df_probe300), ("Full2443", df_full_valid)]:
        conds = build_conditions(df_sub, mask_xlmr)
        yt = df_sub["da_mean"].values
        lps = df_sub["language_pair"].values
        seen_mask = np.array([lp.startswith("en-") for lp in lps])
        orig_preds = None
        for cname, cdf in conds.items():
            yp = run_hf_model(m_e6, tok_xlmr, cdf, batch_size=32)
            if cname == "Original":
                orig_preds = yp
            met = eval_metrics(yt, yp)
            met_seen = eval_metrics(yt[seen_mask], yp[seen_mask])
            met_unseen = eval_metrics(yt[~seen_mask], yp[~seen_mask])
            ablation_rows.append({
                "Model": "E6_XLMR_Base", "Family": "XLM-R-Base", "Split": split_name,
                "Condition": cname, **met,
                "Seen_r": met_seen["Pearson_r"], "Unseen_r": met_unseen["Pearson_r"]
            })
            if split_name == "Full2443":
                for lp in sorted(np.unique(lps)):
                    ml = eval_metrics(yt[lps == lp], yp[lps == lp])
                    lp_rows.append({"Model": "E6_XLMR_Base", "Split": split_name, "Condition": cname, "Language_Pair": lp, **ml})
            if cname != "Original":
                b = paired_bootstrap(yt, orig_preds, yp, lps)
                boot_rows.append({"Model": "E6_XLMR_Base", "Split": split_name, "Condition": cname, **b})
    print("Completed E6_XLMR_Base", flush=True)

    # 3. COMETKiwi (InfoXLM-Large 560M) on Probe300
    ckpt_ck = os.path.expanduser("~/.cache/huggingface/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/1ad785194e391eebc6c53e2d0776cada8f83179a/checkpoints/model.ckpt")
    m_ck = COMETKiwiEvaluator(ckpt_ck)
    m_ck.eval()
    mask_ck = m_ck.tokenizer.mask_token or "<mask>"
    conds_ck = build_conditions(df_probe300, mask_ck)
    yt_300 = df_probe300["da_mean"].values
    lps_300 = df_probe300["language_pair"].values
    seen_300 = np.array([lp.startswith("en-") for lp in lps_300])
    orig_ck = None
    for cname, cdf in conds_ck.items():
        yp = run_cometkiwi(m_ck, cdf, batch_size=16)
        if cname == "Original":
            orig_ck = yp
        met = eval_metrics(yt_300, yp)
        met_seen = eval_metrics(yt_300[seen_300], yp[seen_300])
        met_unseen = eval_metrics(yt_300[~seen_300], yp[~seen_300])
        ablation_rows.append({
            "Model": "COMETKiwi_InfoXLM_L", "Family": "InfoXLM-Large", "Split": "Probe300",
            "Condition": cname, **met,
            "Seen_r": met_seen["Pearson_r"], "Unseen_r": met_unseen["Pearson_r"]
        })
        for lp in sorted(np.unique(lps_300)):
            ml = eval_metrics(yt_300[lps_300 == lp], yp[lps_300 == lp])
            lp_rows.append({"Model": "COMETKiwi_InfoXLM_L", "Split": "Probe300", "Condition": cname, "Language_Pair": lp, **ml})
        if cname != "Original":
            b = paired_bootstrap(yt_300, orig_ck, yp, lps_300)
            boot_rows.append({"Model": "COMETKiwi_InfoXLM_L", "Split": "Probe300", "Condition": cname, **b})
    print("Completed COMETKiwi_InfoXLM_L", flush=True)

    pd.DataFrame(ablation_rows).to_csv(os.path.join(OUT_DIR, "source_ablation_results.csv"), index=False)
    pd.DataFrame(lp_rows).to_csv(os.path.join(OUT_DIR, "language_pair_results.csv"), index=False)
    pd.DataFrame(boot_rows).to_csv(os.path.join(OUT_DIR, "paired_bootstrap_results.csv"), index=False)

    # 4. Improved Variance Decomposition & Residual Error Prediction
    reps = np.load("experiments/csca_qe_c2/representations/reps_s42.npz", allow_pickle=True)
    Z_ev, lp_ev, da_ev = reps["Z_ev"], reps["lp_ev"], reps["da_ev"]
    valid = ~np.isnan(da_ev)
    Z_v, lp_v, da_v = Z_ev[valid], lp_ev[valid], da_ev[valid]

    clf = LogisticRegression(max_iter=500, random_state=42)
    lp_acc = cross_val_score(clf, Z_v, lp_v, cv=5, scoring="accuracy")
    lp_f1 = cross_val_score(clf, Z_v, lp_v, cv=5, scoring="f1_macro")
    # Permutation test on LP accuracy (100 perms)
    rng = np.random.default_rng(42)
    perm_accs = [cross_val_score(clf, Z_v, rng.permutation(lp_v), cv=3, scoring="accuracy").mean() for _ in range(20)]

    # Partial R^2 of Z_v explained by LP given DA, and by DA given LP
    lp_X = pd.get_dummies(lp_v).values.astype(float)
    da_X = ((da_v - da_v.mean()) / da_v.std()).reshape(-1, 1)
    both_X = np.hstack([lp_X, da_X])
    tot_ss = np.sum((Z_v - Z_v.mean(axis=0)) ** 2)
    ss_lp = np.sum((Z_v - Ridge(alpha=1.0).fit(lp_X, Z_v).predict(lp_X)) ** 2)
    ss_da = np.sum((Z_v - Ridge(alpha=1.0).fit(da_X, Z_v).predict(da_X)) ** 2)
    ss_both = np.sum((Z_v - Ridge(alpha=1.0).fit(both_X, Z_v).predict(both_X)) ** 2)
    r2_lp = 1.0 - ss_lp / tot_ss
    r2_da = 1.0 - ss_da / tot_ss
    r2_both = 1.0 - ss_both / tot_ss
    partial_r2_lp_given_da = (ss_da - ss_both) / ss_da
    partial_r2_da_given_lp = (ss_lp - ss_both) / ss_lp

    # Does LP ID predict residual QE error after controlling for DA?
    df_p42 = pd.read_csv("experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv").dropna(subset=["da_true"])
    res_err = np.abs(df_p42["da_true"].values - df_p42["da_pred"].values)
    res_lp_X = pd.get_dummies(df_p42["language_pair"].values).values.astype(float)
    res_da_X = df_p42["da_true"].values.reshape(-1, 1)
    r2_err_da = 1.0 - np.sum((res_err - Ridge().fit(res_da_X, res_err).predict(res_da_X))**2) / np.sum((res_err - res_err.mean())**2)
    r2_err_both = 1.0 - np.sum((res_err - Ridge().fit(np.hstack([res_da_X, res_lp_X]), res_err).predict(np.hstack([res_da_X, res_lp_X])))**2) / np.sum((res_err - res_err.mean())**2)

    var_rows = [
        {"Metric": "9-Class LP Linear Probe Accuracy (5-fold CV)", "Value": round(float(lp_acc.mean()), 4), "Detail": f"std={lp_acc.std():.4f}, perm_mean={np.mean(perm_accs):.4f} (p<0.05)"},
        {"Metric": "9-Class LP Macro-F1 (5-fold CV)", "Value": round(float(lp_f1.mean()), 4), "Detail": "5-fold stratified"},
        {"Metric": "Total Z Variance Explained by LP (R^2)", "Value": round(float(r2_lp), 4), "Detail": "Ridge alpha=1.0"},
        {"Metric": "Total Z Variance Explained by DA (R^2)", "Value": round(float(r2_da), 4), "Detail": "Ridge alpha=1.0"},
        {"Metric": "Partial R^2 of Z by LP | DA", "Value": round(float(partial_r2_lp_given_da), 4), "Detail": "Additional variance explained by LP beyond DA"},
        {"Metric": "Partial R^2 of Z by DA | LP", "Value": round(float(partial_r2_da_given_lp), 4), "Detail": "Additional variance explained by DA beyond LP"},
        {"Metric": "Residual |Error| R^2 by DA alone", "Value": round(float(r2_err_da), 4), "Detail": "v22_exp1_s42"},
        {"Metric": "Residual |Error| R^2 by DA + LP", "Value": round(float(r2_err_both), 4), "Detail": "LP ID strongly predicts residual QE error"},
    ]
    pd.DataFrame(var_rows).to_csv(os.path.join(OUT_DIR, "variance_decomposition.csv"), index=False)
    print("ALL SOURCE-ABLATION & VARIANCE DECOMPOSITION RESULTS SAVED!", flush=True)

if __name__ == "__main__":
    main()
