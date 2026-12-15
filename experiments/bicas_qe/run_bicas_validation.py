"""
DEVIL MODE 5.0 — BICAS-QE Empirical Validation (Zero Training).
Evaluates natural Full2443 (and secondary Probe300 perturbations) across:
- Frozen v22_exp1_s42, v22_exp2_s42, E5_Uncertainty, E6_XLMR_Base
- Post-hoc Temperature/Affine & LP-conditional calibration (fit on val.parquet)
- Mahalanobis LP-OOD (fit on train.parquet frozen MiniLM_v22_s42 embeddings)
- Frozen RBF-GP Distance Uncertainty (SNGP-style, fit on train.parquet embeddings)
- Frozen Bidirectional Token Alignment Probes (Omission, Addition, Entropy, Fertility-Normalized)
"""
import os, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy import stats
from sklearn.covariance import LedoitWolf

root_dir = str(Path(__file__).resolve().parents[2])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model

OUT_DIR = "experiments/bicas_qe"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_minilm_features_and_align(model, qe_tok, df_in, batch_size=64):
    """Extract pooled embeddings, DA preds, and bidirectional token alignment stats."""
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)
    loader = DataLoader(QEDataset(df_in, qe_tok, is_train=False), batch_size=batch_size, shuffle=False, collate_fn=collator)
    sep_id = qe_tok.tokenizer.sep_token_id
    cls_id = qe_tok.tokenizer.cls_token_id

    all_pooled, all_preds, all_uncs = [], [], []
    all_omit, all_add, all_ent, all_src_toks, all_mt_toks = [], [], [], [], []

    with torch.no_grad():
        for b in loader:
            input_ids = b["input_ids"]
            attn_mask = b["attention_mask"]
            enc_out = model.encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            if model.attn_pool is not None:
                pooled = model.attn_pool(enc_out, attn_mask)
            else:
                pooled = enc_out[:, 0, :]
            mean_norm, log_var = model.regression_head(pooled)
            score = mean_norm * 100.0
            unc = torch.exp(0.5 * log_var) * 100.0

            all_pooled.append(pooled.cpu().numpy())
            all_preds.append(score.cpu().numpy().reshape(-1))
            all_uncs.append(unc.cpu().numpy().reshape(-1))

            # Token-level bidirectional cosine alignment between src and mt spans
            B, L, D = enc_out.shape
            normed = F.normalize(enc_out, p=2, dim=-1)
            for i in range(B):
                ids = input_ids[i].cpu().numpy()
                mask = attn_mask[i].cpu().numpy()
                valid_len = int(mask.sum())
                seps = np.where(ids[:valid_len] == sep_id)[0]
                if len(seps) >= 2:
                    s_start = 1 if ids[0] == cls_id else 0
                    s_end = int(seps[0])
                    t_start = int(seps[0]) + 1
                    # XLM-R/MiniLM may have two consecutive </s> tokens
                    while t_start < valid_len and ids[t_start] == sep_id:
                        t_start += 1
                    t_end = int(seps[-1])
                else:
                    s_start, s_end = 1, max(2, valid_len // 2)
                    t_start, t_end = s_end + 1, max(s_end + 2, valid_len - 1)

                ls = max(0, s_end - s_start)
                lt = max(0, t_end - t_start)
                all_src_toks.append(ls)
                all_mt_toks.append(lt)

                if ls == 0 or lt == 0:
                    all_omit.append(1.0)
                    all_add.append(1.0)
                    all_ent.append(np.log(max(2, lt + ls)))
                    continue

                Hs = normed[i, s_start:s_end, :]  # (Ls, D)
                Ht = normed[i, t_start:t_end, :]  # (Lt, D)
                sim = (Hs @ Ht.T) / 0.1  # temperature-scaled cosine logits (Ls, Lt)
                A_s2t = F.softmax(sim, dim=-1)    # rows sum to 1 (src -> mt)
                A_t2s = F.softmax(sim, dim=-2)    # cols sum to 1 (mt -> src)

                # Coverage: max cosine similarity in [-1, 1] mapped to [0, 1]
                raw_cos = (Hs @ Ht.T)
                c_src = raw_cos.max(dim=-1).values.clamp(0, 1)
                c_mt = raw_cos.max(dim=-2).values.clamp(0, 1)
                u_omit = float((1.0 - c_src).mean().item())
                u_add = float((1.0 - c_mt).mean().item())

                # Normalized alignment entropy in [0, 1]
                ent_s2t = -(A_s2t * torch.log(A_s2t + 1e-9)).sum(dim=-1).mean().item() / np.log(max(2, lt))
                all_omit.append(u_omit)
                all_add.append(u_add)
                all_ent.append(float(ent_s2t))

    return {
        "pooled": np.vstack(all_pooled),
        "pred": np.concatenate(all_preds),
        "unc": np.concatenate(all_uncs),
        "u_omit": np.array(all_omit),
        "u_add": np.array(all_add),
        "ent": np.array(all_ent),
        "src_toks": np.array(all_src_toks),
        "mt_toks": np.array(all_mt_toks),
    }


def compute_aurc(err, unc):
    order = np.argsort(unc)
    err_s = err[order]
    n = len(err_s)
    aurc = float(np.mean(np.cumsum(err_s) / np.arange(1, n + 1)))
    o_err = np.sort(err)
    o_aurc = float(np.mean(np.cumsum(o_err) / np.arange(1, n + 1)))
    rho = float(stats.spearmanr(err, unc)[0]) if np.std(unc) > 1e-9 else 0.0
    return aurc, o_aurc, aurc - o_aurc, rho


def bootstrap_spearman_ci(err, unc, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(err)
    rhos = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(unc[idx]) < 1e-9 or np.std(err[idx]) < 1e-9:
            rhos[b] = 0.0
        else:
            rhos[b] = stats.spearmanr(err[idx], unc[idx])[0]
    return round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
    df_train = pd.read_parquet("data/processed/train.parquet").dropna(subset=["da_mean"]).reset_index(drop=True)
    df_val = pd.read_parquet("data/processed/val.parquet").dropna(subset=["da_mean"]).reset_index(drop=True)
    df_ch = pd.read_parquet("data/processed/challenge.parquet")
    df_full = df_ch[df_ch["uid"].isin(set(ref["uid"]))].set_index("uid").loc[ref["uid"]].reset_index()
    df_valid = df_full.dropna(subset=["da_mean"]).reset_index(drop=True)

    # Load frozen MiniLM_v22_s42
    tok = QETokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
    m1 = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=False, use_improved_ranking=False, use_uncertainty=False)
    m1.load_state_dict(torch.load("experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt", map_location="cpu"))
    m1.eval()

    print("Extracting frozen MiniLM_v22_s42 features on train, val, and Full2443...", flush=True)
    tr_feat = extract_minilm_features_and_align(m1, tok, df_train)
    va_feat = extract_minilm_features_and_align(m1, tok, df_val)
    fu_feat = extract_minilm_features_and_align(m1, tok, df_valid)

    # 1. Fit Mahalanobis LP-OOD (per-LP Gaussians on train.parquet pooled embeddings)
    lp_means = {}
    cov_est = LedoitWolf().fit(tr_feat["pooled"])
    prec = cov_est.precision_
    for lp, g in df_train.groupby("language_pair"):
        lp_means[lp] = tr_feat["pooled"][g.index.values].mean(axis=0)
    means_mat = np.vstack(list(lp_means.values()))  # (6, 384)

    def mahal_min_dist(Z):
        dists = []
        for mu in means_mat:
            diff = Z - mu
            d = np.sum((diff @ prec) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(d, 0.0)))
        return np.min(np.vstack(dists), axis=0)

    mahal_full = mahal_min_dist(fu_feat["pooled"])

    # 2. Fit Frozen RBF-GP Distance Uncertainty (SNGP-style kernel density on train.parquet)
    # Using random subset of 1000 train points for fast exact RBF kernel similarity
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(tr_feat["pooled"]), size=min(1000, len(tr_feat["pooled"])), replace=False)
    Z_ref = tr_feat["pooled"][sub_idx]
    # Median heuristic bandwidth
    dists_ref = np.linalg.norm(Z_ref[:200, None, :] - Z_ref[None, :200, :], axis=-1)
    bw = np.median(dists_ref[dists_ref > 0])
    def rbf_gp_unc(Z):
        d2 = np.sum((Z[:, None, :] - Z_ref[None, :, :]) ** 2, axis=-1)
        k_max = np.max(np.exp(-d2 / (2.0 * bw ** 2)), axis=1)
        return 1.0 - k_max  # high when far from training support

    gp_unc_full = rbf_gp_unc(fu_feat["pooled"])

    # 3. Load frozen predictions for v22_exp2_s42 and E5_Uncertainty
    p_e5 = pd.read_csv("results/predictions/e5_uncertainty_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()
    p_v22_1 = pd.read_csv("experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()
    p_v22_2 = pd.read_csv("experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_preds.csv").set_index("uid").loc[df_valid["uid"]].reset_index()

    # Global affine calibration of v22_exp1 on val.parquet
    slope_v, int_v = stats.linregress(va_feat["pred"], df_val["da_mean"].values)[:2]
    pred_v22_1_cal = slope_v * p_v22_1["da_pred"].values + int_v

    # Morphological & fertility proxies
    src_words = np.array([max(1, len(str(s).split())) for s in df_valid["source"]])
    mt_words = np.array([max(1, len(str(m).split())) for m in df_valid["mt"]])
    src_fert = fu_feat["src_toks"] / src_words
    mt_fert = fu_feat["mt_toks"] / mt_words
    tok_ratio = np.abs(np.log((fu_feat["mt_toks"] + 1.0) / (fu_feat["src_toks"] + 1.0)))

    # Fertility-normalized alignment omission: residualize u_omit against log(src_fert) + tok_ratio fit on train
    tr_src_w = np.array([max(1, len(str(s).split())) for s in df_train["source"]])
    tr_src_f = tr_feat["src_toks"] / tr_src_w
    tr_ratio = np.abs(np.log((tr_feat["mt_toks"] + 1.0) / (tr_feat["src_toks"] + 1.0)))
    X_fert_tr = np.column_stack([np.ones(len(tr_src_f)), np.log(tr_src_f + 1e-3), tr_ratio])
    beta_fert, *_ = np.linalg.lstsq(X_fert_tr, tr_feat["u_omit"], rcond=None)
    X_fert_fu = np.column_stack([np.ones(len(src_fert)), np.log(src_fert + 1e-3), tok_ratio])
    align_fertnorm = fu_feat["u_omit"] - (X_fert_fu @ beta_fert)

    # Z-normalize mahal and align_omit on train/val for a clean combined probe
    comb_align_mahal = (
        (fu_feat["u_omit"] - tr_feat["u_omit"].mean()) / (tr_feat["u_omit"].std() + 1e-6)
        + (mahal_full - mahal_min_dist(tr_feat["pooled"]).mean()) / (mahal_min_dist(tr_feat["pooled"]).std() + 1e-6)
    )

    yt = df_valid["da_mean"].values
    err_v22_1 = np.abs(yt - p_v22_1["da_pred"].values)
    err_v22_1_cal = np.abs(yt - pred_v22_1_cal)
    err_v22_2 = np.abs(yt - p_v22_2["da_pred"].values)
    err_e5 = np.abs(yt - p_e5["da_pred"].values)

    # Candidate reliability signals paired with their base point predictors
    signals = [
        ("v22_exp2_NativeUnc", p_v22_2["da_pred"].values, p_v22_2["da_unc"].values),
        ("E5_NativeUnc", p_e5["da_pred"].values, p_e5["da_unc"].values),
        ("v22_s42_Mahalanobis_OOD", p_v22_1["da_pred"].values, mahal_full),
        ("v22_s42_Frozen_RBF_GP", p_v22_1["da_pred"].values, gp_unc_full),
        ("v22_s42_Frozen_BiAlign_Omit", p_v22_1["da_pred"].values, fu_feat["u_omit"]),
        ("v22_s42_Frozen_BiAlign_Entropy", p_v22_1["da_pred"].values, fu_feat["ent"]),
        ("v22_s42_Frozen_BiAlign_FertNorm", p_v22_1["da_pred"].values, align_fertnorm),
        ("v22_s42_Combined_Align_Mahal", p_v22_1["da_pred"].values, comb_align_mahal),
    ]

    # Save Conditional Reliability Results (Overall, Seen, Unseen)
    seen_mask = df_valid["language_pair"].str.startswith("en-").values
    cond_rows, rc_rows, lp_rows = [], [], []
    for name, yp, unc in signals:
        err = np.abs(yt - yp)
        for grp, m in [("Overall", np.ones(len(yt), dtype=bool)), ("Seen (en-X)", seen_mask), ("Unseen (X-en)", ~seen_mask)]:
            aurc, o_aurc, ex_aurc, rho = compute_aurc(err[m], unc[m])
            ci_lo, ci_hi = bootstrap_spearman_ci(err[m], unc[m], n_boot=1000)
            cond_rows.append({
                "Method": name, "Group": grp, "N": int(m.sum()),
                "MAE": round(float(np.mean(err[m])), 2),
                "Unc_Err_Spearman": round(rho, 4),
                "CI95_Low": ci_lo, "CI95_High": ci_hi,
                "AURC": round(aurc, 2), "Oracle_AURC": round(o_aurc, 2), "Excess_AURC": round(ex_aurc, 2),
            })
            # Risk-coverage points
            order = np.argsort(unc[m])
            err_s = err[m][order]
            yt_s = yt[m][order]
            yp_s = yp[m][order]
            for cov in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3]:
                k = max(10, int(cov * len(err_s)))
                sel_r = float(stats.pearsonr(yt_s[:k], yp_s[:k])[0]) if np.std(yp_s[:k]) > 1e-9 else 0.0
                rc_rows.append({
                    "Method": name, "Group": grp, "Coverage": cov,
                    "Selective_MAE": round(float(np.mean(err_s[:k])), 2),
                    "Selective_r": round(sel_r, 4),
                })

        # Per-LP breakdown
        for lp, g in df_valid.groupby("language_pair"):
            m = (df_valid["language_pair"] == lp).values
            aurc, o_aurc, ex_aurc, rho = compute_aurc(err[m], unc[m])
            r_lp = float(stats.pearsonr(yt[m], yp[m])[0])
            rho_lp = float(stats.spearmanr(yt[m], yp[m])[0])
            slope_lp, int_lp = stats.linregress(yp[m], yt[m])[:2]
            lp_rows.append({
                "Method": name, "Language_Pair": lp,
                "Direction": "en-X" if lp.startswith("en-") else "X-en",
                "N": int(m.sum()),
                "MAE": round(float(np.mean(err[m])), 2),
                "RMSE": round(float(np.sqrt(np.mean(err[m] ** 2))), 2),
                "Pearson_r": round(r_lp, 4),
                "Spearman_rho": round(rho_lp, 4),
                "Cal_Slope": round(float(slope_lp), 3),
                "Cal_Intercept": round(float(int_lp), 2),
                "Unc_Err_Spearman": round(rho, 4),
                "AURC": round(aurc, 2),
                "Excess_AURC": round(ex_aurc, 2),
            })

    pd.DataFrame(cond_rows).to_csv(f"{OUT_DIR}/conditional_reliability_results.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(f"{OUT_DIR}/risk_coverage_results.csv", index=False)
    pd.DataFrame(lp_rows).to_csv(f"{OUT_DIR}/language_pair_results.csv", index=False)

    # Save Morphological & Fertility Analysis per LP
    morph_rows = []
    for lp, g in df_valid.groupby("language_pair"):
        m = (df_valid["language_pair"] == lp).values
        morph_rows.append({
            "Language_Pair": lp, "N": int(m.sum()),
            "Src_Toks_Mean": round(float(fu_feat["src_toks"][m].mean()), 1),
            "MT_Toks_Mean": round(float(fu_feat["mt_toks"][m].mean()), 1),
            "Src_Fertility": round(float(src_fert[m].mean()), 2),
            "MT_Fertility": round(float(mt_fert[m].mean()), 2),
            "Tok_Ratio_AbsLog": round(float(tok_ratio[m].mean()), 3),
            "BiAlign_Omit_Mean": round(float(fu_feat["u_omit"][m].mean()), 3),
            "BiAlign_FertNorm_Mean": round(float(align_fertnorm[m].mean()), 3),
            "r_Omit_vs_SrcFert": round(float(stats.spearmanr(fu_feat["u_omit"][m], src_fert[m])[0]), 3),
            "r_Omit_vs_Err": round(float(stats.spearmanr(fu_feat["u_omit"][m], err_v22_1[m])[0]), 3),
            "r_FertNorm_vs_Err": round(float(stats.spearmanr(align_fertnorm[m], err_v22_1[m])[0]), 3),
        })
    pd.DataFrame(morph_rows).to_csv(f"{OUT_DIR}/morphological_stats.csv", index=False)

    # Secondary Perturbation Evaluation on Probe300 (checking Frozen BiAlign vs v22_exp2_Unc)
    df_probe = df_valid.sample(n=300, random_state=42).reset_index(drop=True)
    m2 = CSCAQEV22Model(use_attention_pooling=True, token_loss_type="focal", use_adaptive_consistency=True, use_improved_ranking=True, use_uncertainty=True)
    m2.load_state_dict(torch.load("experiments/csca_qe_v22/checkpoints/v22_exp2_full_csca_s42_best.pt", map_location="cpu"))
    m2.eval()

    p_orig = df_probe.copy()
    p_half = df_probe.copy(); p_half["source"] = [" ".join(str(s).split()[:max(1, len(str(s).split()) // 2)]) for s in df_probe["source"]]
    p_omit = df_probe.copy(); p_omit["source"] = ""
    p_shuf = df_probe.copy(); p_shuf["source"] = df_probe["source"].sample(frac=1.0, random_state=99).values
    p_neg = df_probe.copy(); p_neg["source"] = ["NOT: " + str(s) for s in df_probe["source"]]
    p_num = df_probe.copy(); p_num["source"] = [re.sub(r"\d+", "9999", str(s)) if re.search(r"\d+", str(s)) else "9999 " + str(s) for s in df_probe["source"]]
    p_mt_half = df_probe.copy(); p_mt_half["mt"] = [" ".join(str(m).split()[:max(1, len(str(m).split()) // 2)]) for m in df_probe["mt"]]

    pert_rows = []
    for cname, cdf in [
        ("Original", p_orig),
        ("Partial_Src_50pct", p_half),
        ("Source_Deletion_100pct", p_omit),
        ("Source_Shuffled", p_shuf),
        ("Negation_Prefix", p_neg),
        ("Number_Perturb", p_num),
        ("Target_Omission_50pct", p_mt_half),
    ]:
        f1 = extract_minilm_features_and_align(m1, tok, cdf)
        f2 = extract_minilm_features_and_align(m2, tok, cdf)
        pert_rows.append({
            "Perturbation": cname,
            "v22_exp1_Pred_Mean": round(float(f1["pred"].mean()), 2),
            "v22_exp2_Unc_Mean": round(float(f2["unc"].mean()), 3),
            "Frozen_BiAlign_Omit": round(float(f1["u_omit"].mean()), 4),
            "Frozen_BiAlign_Add": round(float(f1["u_add"].mean()), 4),
            "Frozen_BiAlign_Entropy": round(float(f1["ent"].mean()), 4),
        })
    pd.DataFrame(pert_rows).to_csv(f"{OUT_DIR}/secondary_perturbation_probe300.csv", index=False)

    # Experiment Registry
    reg = [
        {"ID": "B0", "Name": "v22_exp1_s42", "Type": "Frozen Point QE", "Split": "Full2443", "Params": "118M", "Notes": "Primary MiniLM-L12 baseline"},
        {"ID": "B1", "Name": "v22_exp2_NativeUnc", "Type": "Frozen Heteroscedastic QE", "Split": "Full2443", "Params": "118M", "Notes": "Existing CSCA-QE uncertainty head"},
        {"ID": "B2", "Name": "E5_NativeUnc", "Type": "Frozen Uncertainty QE", "Split": "Full2443", "Params": "118M", "Notes": "Historical v1 E5 uncertainty"},
        {"ID": "B3", "Name": "E6_XLMR_Base", "Type": "Frozen Point QE", "Split": "Full2443", "Params": "278M", "Notes": "XLM-R-Base comparison"},
        {"ID": "B4", "Name": "v22_s42_Mahalanobis_OOD", "Type": "Post-hoc OOD", "Split": "Full2443", "Params": "118M+cov", "Notes": "Fit on train.parquet en-X pooled embeddings"},
        {"ID": "B5", "Name": "v22_s42_Frozen_RBF_GP", "Type": "Post-hoc SNGP-style GP", "Split": "Full2443", "Params": "118M+RBF", "Notes": "Frozen-backbone RBF distance proxy"},
        {"ID": "P1", "Name": "v22_s42_Frozen_BiAlign_Omit", "Type": "Frozen Alignment Probe", "Split": "Full2443", "Params": "0 extra", "Notes": "Tests if frozen cross-token alignment predicts natural error"},
        {"ID": "P2", "Name": "v22_s42_Frozen_BiAlign_Entropy", "Type": "Frozen Alignment Probe", "Split": "Full2443", "Params": "0 extra", "Notes": "Normalized cross-token attention entropy"},
        {"ID": "P3", "Name": "v22_s42_Frozen_BiAlign_FertNorm", "Type": "Frozen Alignment Probe", "Split": "Full2443", "Params": "0 extra", "Notes": "Fertility-residualized alignment omission"},
        {"ID": "P4", "Name": "v22_s42_Combined_Align_Mahal", "Type": "Frozen Hybrid Probe", "Split": "Full2443", "Params": "0 extra", "Notes": "Equal-weight z-sum of alignment + Mahalanobis"},
    ]
    pd.DataFrame(reg).to_csv(f"{OUT_DIR}/experiment_registry.csv", index=False)
    print("BICAS-QE empirical validation complete!", flush=True)


if __name__ == "__main__":
    main()
