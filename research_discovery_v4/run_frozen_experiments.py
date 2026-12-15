"""
DEVIL MODE 4.0 — Frozen Empirical Experiments A, B, and C (Zero Training).
Outputs CSVs to research_discovery_v4/empirical_experiment_results/.
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_score

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from torch.utils.data import DataLoader
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model

OUT_DIR = "research_discovery_v4/empirical_experiment_results"
os.makedirs(OUT_DIR, exist_ok=True)


def run_v22_with_unc(model, qe_tok, df_cond, batch_size=64):
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)
    loader = DataLoader(QEDataset(df_cond, qe_tok, is_train=False), batch_size=batch_size, shuffle=False, collate_fn=collator)
    preds, uncs, feats = [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b["input_ids"], b["attention_mask"], return_loss=False)
            pred_key = "score" if "score" in out else "da_pred"
            preds.append(out[pred_key].cpu().numpy().reshape(-1))
            unc_found = False
            for uk in ["unc", "uncertainty", "da_unc", "sigma"]:
                if uk in out and out[uk] is not None:
                    uncs.append(out[uk].cpu().numpy().reshape(-1))
                    unc_found = True
                    break
            if not unc_found:
                for lk in ["log_var", "da_logvar", "logvar"]:
                    if lk in out and out[lk] is not None:
                        uncs.append(np.exp(0.5 * out[lk].cpu().numpy().reshape(-1)))
                        break
            if "pooled" in out and out["pooled"] is not None:
                feats.append(out["pooled"].cpu().numpy())
    res = {"pred": np.concatenate(preds)}
    if uncs:
        res["unc"] = np.concatenate(uncs)
    if feats:
        res["feat"] = np.vstack(feats)
    return res


def risk_coverage_metrics(yt, yp, unc):
    err = np.abs(yt - yp)
    order = np.argsort(unc)  # lowest uncertainty first
    err_sorted = err[order]
    yt_sorted = yt[order]
    yp_sorted = yp[order]
    n = len(err)
    rows = []
    for cov in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3]:
        k = max(10, int(cov * n))
        r = float(stats.pearsonr(yt_sorted[:k], yp_sorted[:k])[0]) if np.std(yp_sorted[:k]) > 1e-9 else 0.0
        mae = float(np.mean(err_sorted[:k]))
        rows.append((cov, mae, r))
    # AURC
    cum_risk = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    # E-AURC (oracle order)
    oracle_err = np.sort(err)
    oracle_aurc = float(np.mean(np.cumsum(oracle_err) / np.arange(1, n + 1)))
    return rows, aurc, oracle_aurc, float(stats.spearmanr(err, unc)[0])


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
    df_ch = pd.read_parquet("data/processed/challenge.parquet")
    df_full = df_ch[df_ch["uid"].isin(set(ref["uid"]))].set_index("uid").loc[ref["uid"]].reset_index()
    df_valid = df_full.dropna(subset=["da_mean"]).reset_index(drop=True)

    # Load frozen predictions for E5, v22_exp1_s42, v22_exp2_s42
    p_e5 = pd.read_csv("results/predictions/e5_uncertainty_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()
    p_v22_1 = pd.read_csv("experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()
    p_v22_2 = pd.read_csv("experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()

    # =========================================================
    # EXPERIMENT A: Language Identity vs Quality & Annotator Behavior
    # =========================================================
    exp_a_rows = []
    for lp, g in df_valid.groupby("language_pair"):
        idx = g.index.values
        yt = g["da_mean"].values
        da_z = g["da_z_mean"].values if "da_z_mean" in g else np.full_like(yt, np.nan)
        da_std = g["da_std"].dropna().values
        exp_a_rows.append({
            "Language_Pair": lp,
            "Direction": "en-X (Seen)" if lp.startswith("en-") else "X-en (Unseen)",
            "N": len(g),
            "DA_Mean": round(float(np.mean(yt)), 2),
            "DA_Std": round(float(np.std(yt)), 2),
            "DA_Z_Mean": round(float(np.nanmean(da_z)), 3),
            "Annotator_Std_Mean": round(float(np.mean(da_std)) if len(da_std) else np.nan, 2),
            "v22_s42_Pred_Mean": round(float(np.mean(p_v22_1["da_pred"].values[idx])), 2),
            "v22_s42_MAE_Raw": round(float(np.mean(np.abs(yt - p_v22_1["da_pred"].values[idx]))), 2),
            "v22_s42_MAE_Cal": round(float(np.mean(np.abs(yt - p_v22_1["da_pred_cal"].values[idx]))), 2),
            "v22_s42_r": round(float(stats.pearsonr(yt, p_v22_1["da_pred"].values[idx])[0]), 4),
            "E5_Pred_Mean": round(float(np.mean(p_e5["da_pred"].values[idx])), 2),
            "E5_MAE": round(float(np.mean(np.abs(yt - p_e5["da_pred"].values[idx]))), 2),
            "E5_r": round(float(stats.pearsonr(yt, p_e5["da_pred"].values[idx])[0]), 4),
        })
    df_a = pd.DataFrame(exp_a_rows)
    df_a.to_csv(f"{OUT_DIR}/expA_language_identity_quality.csv", index=False)

    # Check if LP adds predictive error beyond DA_Z_mean (normalized annotator score)
    valid_z = df_valid.dropna(subset=["da_z_mean"]).copy()
    idx_z = valid_z.index.values
    err_z = np.abs(valid_z["da_mean"].values - p_v22_1["da_pred"].values[idx_z])
    X_da = valid_z[["da_mean"]].values
    X_lp = pd.get_dummies(valid_z["language_pair"]).values
    r2_da = Ridge(alpha=1.0).fit(X_da, err_z).score(X_da, err_z)
    r2_dalp = Ridge(alpha=1.0).fit(np.hstack([X_da, X_lp]), err_z).score(np.hstack([X_da, X_lp]), err_z)
    # Within-LP z-score correlation vs raw DA correlation
    r_raw_pooled = float(stats.pearsonr(valid_z["da_mean"], p_v22_1["da_pred"].values[idx_z])[0])
    r_z_pooled = float(stats.pearsonr(valid_z["da_z_mean"], p_v22_1["da_pred"].values[idx_z])[0])
    pd.DataFrame([
        {"Metric": "Residual_AbsErr_R2_DA_only", "Value": round(r2_da, 4)},
        {"Metric": "Residual_AbsErr_R2_DA_plus_LP", "Value": round(r2_dalp, 4)},
        {"Metric": "v22_s42_Pooled_r_vs_Raw_DA", "Value": round(r_raw_pooled, 4)},
        {"Metric": "v22_s42_Pooled_r_vs_Z_DA", "Value": round(r_z_pooled, 4)},
    ]).to_csv(f"{OUT_DIR}/expA_residual_summary.csv", index=False)

    # =========================================================
    # EXPERIMENT B: Conditional Reliability & Risk-Coverage
    # =========================================================
    exp_b_rows = []
    rc_rows = []
    for mname, df_p in [("E5_Uncertainty", p_e5), ("v22_exp2_FullCSCA", p_v22_2)]:
        yt = df_valid["da_mean"].values
        yp = df_p["da_pred"].values
        unc = df_p["da_unc"].values
        err = np.abs(yt - yp)

        # Overall Risk-Coverage
        cov_list, aurc, o_aurc, unc_rho = risk_coverage_metrics(yt, yp, unc)
        for cov, mae, r in cov_list:
            rc_rows.append({"Model": mname, "Group": "Overall", "Coverage": cov, "Selective_MAE": round(mae, 2), "Selective_r": round(r, 4), "AURC": round(aurc, 2), "Oracle_AURC": round(o_aurc, 2), "Unc_Err_Spearman": round(unc_rho, 4)})

        # Group-conditional reliability (by LP and Direction)
        for grp_name, mask in [("Seen (en-X)", df_valid["language_pair"].str.startswith("en-").values), ("Unseen (X-en)", ~df_valid["language_pair"].str.startswith("en-").values)]:
            _, g_aurc, g_oaurc, g_rho = risk_coverage_metrics(yt[mask], yp[mask], unc[mask])
            # Confident-when-wrong: mean unc on top 20% errors vs bottom 20% errors
            q80 = np.percentile(err[mask], 80)
            q20 = np.percentile(err[mask], 20)
            unc_high_err = float(np.mean(unc[mask][err[mask] >= q80]))
            unc_low_err = float(np.mean(unc[mask][err[mask] <= q20]))
            exp_b_rows.append({
                "Model": mname, "Group": grp_name, "N": int(mask.sum()),
                "MAE": round(float(np.mean(err[mask])), 2),
                "Unc_Mean": round(float(np.mean(unc[mask])), 3),
                "Unc_Std": round(float(np.std(unc[mask])), 3),
                "Unc_Err_Spearman": round(g_rho, 4),
                "AURC": round(g_aurc, 2), "Oracle_AURC": round(g_oaurc, 2),
                "Excess_AURC": round(g_aurc - g_oaurc, 2),
                "Unc_on_Top20pct_Err": round(unc_high_err, 3),
                "Unc_on_Bot20pct_Err": round(unc_low_err, 3),
            })

        for lp, g in df_valid.groupby("language_pair"):
            mask = (df_valid["language_pair"] == lp).values
            _, g_aurc, g_oaurc, g_rho = risk_coverage_metrics(yt[mask], yp[mask], unc[mask])
            exp_b_rows.append({
                "Model": mname, "Group": lp, "N": int(mask.sum()),
                "MAE": round(float(np.mean(err[mask])), 2),
                "Unc_Mean": round(float(np.mean(unc[mask])), 3),
                "Unc_Std": round(float(np.std(unc[mask])), 3),
                "Unc_Err_Spearman": round(g_rho, 4),
                "AURC": round(g_aurc, 2), "Oracle_AURC": round(g_oaurc, 2),
                "Excess_AURC": round(g_aurc - g_oaurc, 2),
                "Unc_on_Top20pct_Err": np.nan, "Unc_on_Bot20pct_Err": np.nan,
            })

    pd.DataFrame(exp_b_rows).to_csv(f"{OUT_DIR}/expB_conditional_reliability.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(f"{OUT_DIR}/expB_risk_coverage.csv", index=False)

    # =========================================================
    # EXPERIMENT C: Evidence Sufficiency (Controlled Perturbations on Probe300)
    # Using v22_exp2_full_csca_s42 (which has BOTH DA pred and Uncertainty head!)
    # =========================================================
    df_probe = df_valid.sample(n=300, random_state=42).reset_index(drop=True)
    tok = QETokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
    mask_tok = tok.tokenizer.mask_token or "<mask>"

    m_unc = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=True, use_improved_ranking=True, use_uncertainty=True)
    m_unc.load_state_dict(torch.load("experiments/csca_qe_v22/checkpoints/v22_exp2_full_csca_s42_best.pt", map_location="cpu"))
    m_unc.eval()

    # Build controlled evidence sufficiency perturbations
    c_orig = df_probe.copy()
    c_omit = df_probe.copy(); c_omit["source"] = ""
    c_shuf = df_probe.copy(); c_shuf["source"] = df_probe["source"].sample(frac=1.0, random_state=99).values
    c_half = df_probe.copy()
    c_half["source"] = [" ".join(str(s).split()[:max(1, len(str(s).split()) // 2)]) for s in df_probe["source"]]
    c_neg = df_probe.copy()
    c_neg["source"] = ["NOT: " + str(s) for s in df_probe["source"]]
    c_mask = df_probe.copy()
    c_mask["source"] = [" ".join([mask_tok] * max(1, min(len(str(s).split()), 25))) for s in df_probe["source"]]

    yt_p = df_probe["da_mean"].values
    seen_p = df_probe["language_pair"].str.startswith("en-").values
    exp_c_rows = []
    orig_out = None
    for cname, cdf in [
        ("1_Original", c_orig),
        ("2_Partial_Source_50pct", c_half),
        ("3_Contradictory_NegPrefix", c_neg),
        ("4_Source_Omission_Empty", c_omit),
        ("5_Source_Mismatch_Shuffled", c_shuf),
        ("6_Source_Masked_Ctrl", c_mask),
    ]:
        out = run_v22_with_unc(m_unc, tok, cdf)
        yp = out["pred"]
        unc = out.get("unc", np.zeros_like(yp))
        if cname == "1_Original":
            orig_out = (yp, unc)
        mae = float(np.mean(np.abs(yt_p - yp)))
        r_pool = float(stats.pearsonr(yt_p, yp)[0])
        r_seen = float(stats.pearsonr(yt_p[seen_p], yp[seen_p])[0])
        r_unseen = float(stats.pearsonr(yt_p[~seen_p], yp[~seen_p])[0])
        exp_c_rows.append({
            "Condition": cname,
            "Pred_Mean": round(float(np.mean(yp)), 2),
            "Pred_Std": round(float(np.std(yp)), 2),
            "Unc_Mean": round(float(np.mean(unc)), 3),
            "Unc_Std": round(float(np.std(unc)), 3),
            "Delta_Unc_vs_Orig": round(float(np.mean(unc - orig_out[1])), 3),
            "Mean_Abs_Pred_Shift": round(float(np.mean(np.abs(yp - orig_out[0]))), 2),
            "Pooled_r": round(r_pool, 4),
            "Seen_r": round(r_seen, 4),
            "Unseen_r": round(r_unseen, 4),
            "MAE": round(mae, 2),
        })
    pd.DataFrame(exp_c_rows).to_csv(f"{OUT_DIR}/expC_evidence_sufficiency.csv", index=False)
    print("Finished Experiments A, B, C successfully!", flush=True)


if __name__ == "__main__":
    main()
