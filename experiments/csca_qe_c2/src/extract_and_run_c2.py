"""
Zero-Shot Unsupervised Representation Adaptation (C2) Extraction & Evaluation Pipeline.
NO model training (0 epochs). Uses frozen v22_exp1_attn_focal checkpoints (Seeds 42, 43, 44).
Strict inductive separation: source stats from train.parquet (no labels), target stats from
disjoint challenge pool (no eval UIDs, no labels), evaluated on matched 2,500 eval UIDs.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy import stats
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.dataset import QEDataset, QECollator
from src.tokenizer import QETokenizer
from experiments.csca_qe_v22.src.model_v22 import CSCAQEV22Model

C2_DIR = "experiments/csca_qe_c2"
REP_DIR = os.path.join(C2_DIR, "representations")
STAT_DIR = os.path.join(C2_DIR, "stats")
EVAL_DIR = os.path.join(C2_DIR, "evaluation")
os.makedirs(REP_DIR, exist_ok=True)
os.makedirs(STAT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

def extract_embeddings_for_seed(seed: int, df_train: pd.DataFrame, df_adapt: pd.DataFrame, df_eval: pd.DataFrame):
    cache_path = os.path.join(REP_DIR, f"reps_s{seed}.npz")
    ckpt_path = f"experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s{seed}_best.pt"
    device = torch.device("cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 8))

    model = CSCAQEV22Model(
        encoder_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        use_attention_pooling=True,
        token_loss_type="focal",
        use_adaptive_consistency=False,
        use_improved_ranking=False,
        use_uncertainty=False
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        return model, {k: data[k] for k in data.files}

    qe_tok = QETokenizer(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length=128)
    collator = QECollator(pad_token_id=qe_tok.tokenizer.pad_token_id or 1)

    def _run_df(df):
        ds = QEDataset(df, qe_tok, is_train=False)
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collator)
        embs, lps, das, uids = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                out = model.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                z = model.attn_pool(out.last_hidden_state, batch["attention_mask"]).cpu().numpy()
                embs.append(z)
                lps.extend(batch["language_pair"])
                das.extend(batch["da_mean"].numpy())
                uids.extend(batch["uid"])
        return np.vstack(embs), np.array(lps), np.array(das, dtype=float), np.array(uids)

    print(f"[Seed {seed}] Extracting train (2400), adapt ({len(df_adapt)}), eval ({len(df_eval)}) embeddings...", flush=True)
    Z_tr, lp_tr, da_tr, uid_tr = _run_df(df_train)
    Z_ad, lp_ad, _, uid_ad = _run_df(df_adapt)  # Note: da_mean NOT extracted for adapt!
    Z_ev, lp_ev, da_ev, uid_ev = _run_df(df_eval)

    np.savez(
        cache_path,
        Z_tr=Z_tr, lp_tr=lp_tr, da_tr=da_tr, uid_tr=uid_tr,
        Z_ad=Z_ad, lp_ad=lp_ad, uid_ad=uid_ad,
        Z_ev=Z_ev, lp_ev=lp_ev, da_ev=da_ev, uid_ev=uid_ev
    )
    return model, {
        "Z_tr": Z_tr, "lp_tr": lp_tr, "da_tr": da_tr, "uid_tr": uid_tr,
        "Z_ad": Z_ad, "lp_ad": lp_ad, "uid_ad": uid_ad,
        "Z_ev": Z_ev, "lp_ev": lp_ev, "da_ev": da_ev, "uid_ev": uid_ev
    }

def mat_sqrt_inv(cov: np.ndarray, reg: float = 1e-4, power: float = 0.5):
    eigvals, eigvecs = np.linalg.eigh(cov + reg * np.eye(cov.shape[0]))
    eigvals = np.clip(eigvals, 1e-6, None)
    return (eigvecs * (eigvals ** power)) @ eigvecs.T

def predict_from_embeddings(model, Z: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        zt = torch.tensor(Z, dtype=torch.float32)
        mean_norm, _ = model.regression_head(zt)
        return (mean_norm * 100.0).numpy()

def compute_metrics(yt: np.ndarray, yp: np.ndarray):
    mask = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask], yp[mask]
    if len(yt) < 2 or np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "mae": 999.0, "rmse": 999.0, "n": int(len(yt))}
    return {
        "pearson_r": float(stats.pearsonr(yt, yp)[0]),
        "spearman_rho": float(stats.spearmanr(yt, yp)[0]),
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "n": int(len(yt))
    }

def apply_adaptation(method: str, Z_tr: np.ndarray, Z_ad_lp: np.ndarray, Z_ev_lp: np.ndarray):
    mu_s = Z_tr.mean(axis=0)
    std_s = Z_tr.std(axis=0) + 1e-6
    cov_s = np.cov(Z_tr, rowvar=False)

    mu_t = Z_ad_lp.mean(axis=0)
    std_t = Z_ad_lp.std(axis=0) + 1e-6
    cov_t = np.cov(Z_ad_lp, rowvar=False)

    if method == "E0_baseline":
        return Z_ev_lp.copy(), 0.0
    elif method == "E1_mean_center":
        Z_out = (Z_ev_lp - mu_t) + mu_s
    elif method == "E1b_zero_center":
        Z_out = Z_ev_lp - mu_t
    elif method == "E2_var_norm":
        Z_out = ((Z_ev_lp - mu_t) / std_t) * std_s + mu_s
    elif method == "E3_reg_whiten":
        W = mat_sqrt_inv(cov_s, reg=0.1, power=0.5) @ mat_sqrt_inv(cov_t, reg=0.1, power=-0.5)
        Z_out = Z_ev_lp @ W.T
    elif method == "E4_outlier_rem":
        # Top-10 mismatched dims by standardized mean shift |mu_t - mu_s| / std_s
        shift = np.abs(mu_t - mu_s) / std_s
        top_k = np.argsort(shift)[-10:]
        Z_out = Z_ev_lp.copy()
        Z_out[:, top_k] = mu_s[top_k]
    elif method == "ZCA_whiten":
        W = mat_sqrt_inv(cov_t, reg=1e-3, power=-0.5)
        Z_out = (Z_ev_lp - mu_t) @ W.T
    elif method == "PCA_whiten":
        eigvals, eigvecs = np.linalg.eigh(cov_t + 1e-3 * np.eye(cov_t.shape[0]))
        eigvals = np.clip(eigvals, 1e-6, None)
        W = np.diag(eigvals ** -0.5) @ eigvecs.T
        Z_out = (Z_ev_lp - mu_t) @ W.T
    elif method == "CORAL":
        W = mat_sqrt_inv(cov_s, reg=1.0, power=0.5) @ mat_sqrt_inv(cov_t, reg=1.0, power=-0.5)
        Z_out = (Z_ev_lp - mu_t) @ W.T + mu_s
    elif method == "E5_center_whiten":
        W = mat_sqrt_inv(cov_s, reg=0.1, power=0.5) @ mat_sqrt_inv(cov_t, reg=0.1, power=-0.5)
        Z_out = (Z_ev_lp - mu_t) @ W.T + mu_s
    elif method == "E6_full_c2":
        # Outlier dampening on top-10 shifted dims + regularized whitening + mean centering
        shift = np.abs(mu_t - mu_s) / std_s
        top_k = np.argsort(shift)[-10:]
        Z_ad_clean = Z_ad_lp.copy()
        Z_ev_clean = Z_ev_lp.copy()
        Z_ad_clean[:, top_k] = 0.5 * Z_ad_clean[:, top_k] + 0.5 * mu_s[top_k]
        Z_ev_clean[:, top_k] = 0.5 * Z_ev_clean[:, top_k] + 0.5 * mu_s[top_k]
        mu_tc = Z_ad_clean.mean(axis=0)
        cov_tc = np.cov(Z_ad_clean, rowvar=False)
        W = mat_sqrt_inv(cov_s, reg=0.1, power=0.5) @ mat_sqrt_inv(cov_tc, reg=0.1, power=-0.5)
        Z_out = (Z_ev_clean - mu_tc) @ W.T + mu_s
    else:
        raise ValueError(method)

    drift = float(np.mean(np.linalg.norm(Z_out - Z_ev_lp, axis=1)))
    return Z_out, drift

def main():
    df_train = pd.read_parquet("data/processed/train.parquet")
    ref = pd.read_csv("results/predictions/e1_regression_preds.csv")
    eval_uids = set(ref["uid"].tolist())
    df_ch = pd.read_parquet("data/processed/challenge.parquet")
    df_eval = df_ch[df_ch["uid"].isin(eval_uids)].set_index("uid").loc[ref["uid"]].reset_index()
    df_adapt = df_ch[~df_ch["uid"].isin(eval_uids)].reset_index(drop=True)

    methods = [
        "E0_baseline", "E1_mean_center", "E1b_zero_center", "E2_var_norm",
        "E3_reg_whiten", "E4_outlier_rem", "ZCA_whiten", "PCA_whiten",
        "CORAL", "E5_center_whiten", "E6_full_c2"
    ]

    reg_rows, lp_rows, rep_rows = [], [], []
    eval_preds_s42 = {}

    for seed in [42, 43, 44]:
        model, reps = extract_embeddings_for_seed(seed, df_train, df_adapt, df_eval)
        Z_tr = reps["Z_tr"]
        Z_ad, lp_ad = reps["Z_ad"], reps["lp_ad"]
        Z_ev, lp_ev, da_ev, uid_ev = reps["Z_ev"], reps["lp_ev"], reps["da_ev"], reps["uid_ev"]

        # Record representation geometry stats once per LP for seed 42
        if seed == 42:
            mu_s = Z_tr.mean(axis=0)
            cov_s = np.cov(Z_tr, rowvar=False)
            var_s = Z_tr.var(axis=0)
            for lp in sorted(np.unique(lp_ev)):
                Z_ad_lp = Z_ad[lp_ad == lp]
                mu_t = Z_ad_lp.mean(axis=0)
                cov_t = np.cov(Z_ad_lp, rowvar=False)
                var_t = Z_ad_lp.var(axis=0)
                rep_rows.append({
                    "Language_Pair": lp,
                    "Seen_in_Train": lp.startswith("en-"),
                    "N_Adapt": int(len(Z_ad_lp)),
                    "Mean_L2_Dist": round(float(np.linalg.norm(mu_s - mu_t)), 4),
                    "Var_L2_Dist": round(float(np.linalg.norm(var_s - var_t)), 4),
                    "Cov_Frob_Mismatch": round(float(np.linalg.norm(cov_s - cov_t, ord="fro")), 4),
                    "Max_Dim_Z_Shift": round(float(np.max(np.abs(mu_t - mu_s) / (Z_tr.std(axis=0) + 1e-6))), 4)
                })

        for method in methods:
            Z_ev_adapted = np.zeros_like(Z_ev)
            drifts = []
            for lp in np.unique(lp_ev):
                idx_ev = (lp_ev == lp)
                idx_ad = (lp_ad == lp)
                Z_out, d = apply_adaptation(method, Z_tr, Z_ad[idx_ad], Z_ev[idx_ev])
                Z_ev_adapted[idx_ev] = Z_out
                drifts.append(d)

            preds = predict_from_embeddings(model, Z_ev_adapted)
            if seed == 42:
                eval_preds_s42[method] = pd.DataFrame({
                    "uid": uid_ev, "language_pair": lp_ev, "da_true": da_ev, "da_pred": preds
                })

            m_pool = compute_metrics(da_ev, preds)
            seen_mask = np.array([lp.startswith("en-") for lp in lp_ev])
            m_seen = compute_metrics(da_ev[seen_mask], preds[seen_mask])
            m_unseen = compute_metrics(da_ev[~seen_mask], preds[~seen_mask])

            lp_r, lp_rho = [], []
            for lp in sorted(np.unique(lp_ev)):
                mask_lp = (lp_ev == lp)
                ml = compute_metrics(da_ev[mask_lp], preds[mask_lp])
                lp_r.append(ml["pearson_r"])
                lp_rho.append(ml["spearman_rho"])
                lp_rows.append({
                    "Seed": seed, "Method": method, "Language_Pair": lp,
                    "Seen": lp.startswith("en-"), "N": ml["n"],
                    "Pearson_r": round(ml["pearson_r"], 4),
                    "Spearman_rho": round(ml["spearman_rho"], 4),
                    "MAE": round(ml["mae"], 2),
                    "RMSE": round(ml["rmse"], 2),
                    "Pred_Mean": round(float(np.mean(preds[mask_lp])), 2)
                })

            reg_rows.append({
                "Seed": seed, "Method": method,
                "Pooled_r": round(m_pool["pearson_r"], 4),
                "Pooled_rho": round(m_pool["spearman_rho"], 4),
                "Pooled_MAE": round(m_pool["mae"], 2),
                "Pooled_RMSE": round(m_pool["rmse"], 2),
                "Macro_r": round(float(np.mean(lp_r)), 4),
                "Macro_rho": round(float(np.mean(lp_rho)), 4),
                "Seen_r": round(m_seen["pearson_r"], 4),
                "Seen_MAE": round(m_seen["mae"], 2),
                "Unseen_r": round(m_unseen["pearson_r"], 4),
                "Unseen_MAE": round(m_unseen["mae"], 2),
                "Mean_Drift": round(float(np.mean(drifts)), 4)
            })

    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(os.path.join(C2_DIR, "experiment_registry.csv"), index=False)
    pd.DataFrame(lp_rows).to_csv(os.path.join(C2_DIR, "language_pair_results.csv"), index=False)
    pd.DataFrame(rep_rows).to_csv(os.path.join(C2_DIR, "representation_analysis.csv"), index=False)

    # Aggregate 3-seed Mean +/- Std for comparison_results.csv
    agg = df_reg.groupby("Method").agg(
        Pooled_r_Mean=("Pooled_r", "mean"), Pooled_r_Std=("Pooled_r", "std"),
        Pooled_rho_Mean=("Pooled_rho", "mean"),
        Pooled_MAE_Mean=("Pooled_MAE", "mean"), Pooled_MAE_Std=("Pooled_MAE", "std"),
        Macro_r_Mean=("Macro_r", "mean"),
        Seen_r_Mean=("Seen_r", "mean"), Seen_MAE_Mean=("Seen_MAE", "mean"),
        Unseen_r_Mean=("Unseen_r", "mean"), Unseen_MAE_Mean=("Unseen_MAE", "mean"),
        Mean_Drift=("Mean_Drift", "mean")
    ).reset_index().round(4)
    agg.to_csv(os.path.join(C2_DIR, "comparison_results.csv"), index=False)

    # Paired bootstrap (B=2000) vs E0_baseline on seed 42
    df_e0 = eval_preds_s42["E0_baseline"].dropna(subset=["da_true"]).reset_index(drop=True)
    rng = np.random.default_rng(42)
    lp_idx = [np.where(df_e0["language_pair"].values == lp)[0] for lp in np.unique(df_e0["language_pair"].values)]
    boot_rows = []
    for method in methods:
        if method == "E0_baseline":
            continue
        df_m = eval_preds_s42[method].dropna(subset=["da_true"]).reset_index(drop=True)
        yt = df_e0["da_true"].values
        y0 = df_e0["da_pred"].values
        ym = df_m["da_pred"].values
        r0, rm = stats.pearsonr(yt, y0)[0], stats.pearsonr(yt, ym)[0]
        dr_b, dmae_b = [], []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in lp_idx])
            dr_b.append(stats.pearsonr(yt[idx], ym[idx])[0] - stats.pearsonr(yt[idx], y0[idx])[0])
            dmae_b.append(np.mean(np.abs(yt[idx] - ym[idx])) - np.mean(np.abs(yt[idx] - y0[idx])))
        dr_b, dmae_b = np.array(dr_b), np.array(dmae_b)
        boot_rows.append({
            "Method": method, "r_base": round(r0, 4), "r_method": round(rm, 4),
            "delta_r": round(rm - r0, 4),
            "ci95_dr": [round(float(np.percentile(dr_b, 2.5)), 4), round(float(np.percentile(dr_b, 97.5)), 4)],
            "p_val_r_gt": round(float(np.mean(dr_b <= 0)), 4),
            "delta_mae": round(float(np.mean(np.abs(yt - ym)) - np.mean(np.abs(yt - y0))), 3),
            "ci95_dmae": [round(float(np.percentile(dmae_b, 2.5)), 3), round(float(np.percentile(dmae_b, 97.5)), 3)]
        })
    with open(os.path.join(EVAL_DIR, "bootstrap_results.json"), "w") as f:
        json.dump(boot_rows, f, indent=2)

    print("\n=== 3-SEED AGGREGATED C2 COMPARISON ===")
    print(agg.to_string(index=False))

if __name__ == "__main__":
    main()
