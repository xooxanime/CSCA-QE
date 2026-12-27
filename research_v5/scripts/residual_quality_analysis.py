"""
Phase 3 - Section 5: Natural Human-Score Residual Evaluation.

Determines how much predictive information in MiniLM (s42, s43, s44) and XLM-R E7
survives after controlling for length and language via source-grouped 5-fold cross-fitting:
  Y_hat = f_Y(length_features, language_pair)  -> Y_res = Y - Y_hat
  Q_hat = f_Q(length_features, language_pair)  -> Q_res = Q - Q_hat

Evaluates:
- corr(Q_res, Y_res) and partial correlation
- Incremental held-out R^2 and MAE improvement beyond nuisance baseline f_Y
- Conditional permutation importance
- Within-language residual correlation
- Comparison of nuisance models: src_len only, mt_len only, len_ratio only, all length + LP

Outputs:
  research_v5/results/residual_quality.csv
  research_v5/results/residual_per_language.csv
  research_v5/results/residual_nuisance_ablation.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModel, AutoTokenizer
from experiments.csca_qe_v2.src.model_v2 import CSCAQEV2Model, HeteroscedasticRegressionHead, TokenClassificationHeadV2

RES_DIR = ROOT / "research_v5" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
XLMR_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "xlmr_tok")

LENGTH_FEATURES = [
    "src_word_len", "mt_word_len", "src_mt_word_ratio",
    "src_subword_len", "mt_subword_len", "src_mt_subword_ratio", "mt_subword_per_word",
]


def load_xlmr_e7():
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


def oof_nuisance_predict(df, num_cols, use_lp, target, groups, reg_type="gbr", seed=42):
    gkf = GroupKFold(n_splits=5)
    cols = num_cols + (["language_pair"] if use_lp else [])
    oof = np.zeros(len(df), dtype=float)
    for fold, (tr, te) in enumerate(gkf.split(df, target, groups=groups)):
        trs = [("num", StandardScaler(), num_cols)]
        if use_lp:
            trs.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"]))
        pre = ColumnTransformer(trs)
        reg = Ridge(alpha=10.0) if reg_type == "ridge" else GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed + fold
        )
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(df.iloc[tr][cols], target[tr])
        oof[te] = pipe.predict(df.iloc[te][cols])
    return oof


def main():
    tf = pd.read_csv(ROOT / "research_v3" / "predictions" / "token_features.csv")
    tf = tf[tf["has_da"] & tf["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    tf["norm_source"] = tf["source"].astype(str).str.strip().str.lower()

    # Stratified 1,200-row subset (200/LP x 6 LPs) for fair MiniLM vs XLM-R comparison
    val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
    tf_sub = pd.concat([g.sample(n=200, random_state=42) for _, g in tf.groupby("language_pair")], ignore_index=True)
    tf_sub = tf_sub.merge(val[["uid", "mt"]], on="uid", how="left")

    print(f"Scoring XLM-R E7 on stratified N={len(tf_sub)} validation rows...")
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    m_xlmr, t_xlmr = load_xlmr_e7()
    xlmr_scores = np.zeros(len(tf_sub), dtype=float)
    srcs, mts = tf_sub["source"].astype(str).tolist(), tf_sub["mt"].astype(str).tolist()
    with torch.inference_mode():
        for i in range(0, len(tf_sub), 64):
            enc = t_xlmr(srcs[i:i + 64], mts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
            xlmr_scores[i:i + 64] = m_xlmr(enc["input_ids"], enc["attention_mask"], return_loss=False)["score"].numpy()
    tf_sub["xlmr_e7_score"] = xlmr_scores

    # 1. Nuisance baseline comparison on full val (N=3,050)
    y_full = tf["da_mean"].values.astype(float)
    g_full = tf["norm_source"].values
    nuis_specs = [
        ("src_len_only", ["src_word_len", "src_subword_len"], False),
        ("mt_len_only", ["mt_word_len", "mt_subword_len"], False),
        ("len_ratio_only", ["src_mt_word_ratio", "src_mt_subword_ratio"], False),
        ("all_len_only", LENGTH_FEATURES, False),
        ("lp_only", ["src_word_len"], False),  # placeholder overridden below
        ("all_len_plus_lp", LENGTH_FEATURES, True),
    ]
    nuis_rows = []
    for nname, ncols, ulp in nuis_specs:
        if nname == "lp_only":
            # LP-only OOF mean
            gkf = GroupKFold(n_splits=5)
            yhat = np.zeros(len(tf))
            for tr, te in gkf.split(tf, y_full, groups=g_full):
                means = tf.iloc[tr].groupby("language_pair")["da_mean"].mean().to_dict()
                yhat[te] = tf.iloc[te]["language_pair"].map(means).values
        else:
            yhat = oof_nuisance_predict(tf, ncols, ulp, y_full, g_full, reg_type="gbr")
        r2 = 1.0 - np.sum((y_full - yhat) ** 2) / np.sum((y_full - np.mean(y_full)) ** 2)
        nuis_rows.append({
            "nuisance_model": nname, "n": len(tf),
            "mae": round(float(np.mean(np.abs(y_full - yhat))), 4),
            "r2": round(float(r2), 4),
            "pearson_r": round(float(stats.pearsonr(y_full, yhat)[0]), 4),
        })
    pd.DataFrame(nuis_rows).to_csv(RES_DIR / "residual_nuisance_ablation.csv", index=False)

    # 2. Residual evaluation (Y_res vs Q_res) on matched N=1,200 (all models) AND N=3,050 (MiniLM)
    res_rows = []
    lp_res_rows = []

    datasets_to_eval = [
        ("val_1200_matched", tf_sub, [
            ("MiniLM_Exp1_s42", "raw_pred_score"),
            ("MiniLM_Exp1_s43", "pred_score_s43"),
            ("MiniLM_Exp1_s44", "pred_score_s44"),
            ("XLM-R_E7", "xlmr_e7_score"),
        ]),
        ("val_3050_full", tf, [
            ("MiniLM_Exp1_s42", "raw_pred_score"),
            ("MiniLM_Exp1_s43", "pred_score_s43"),
            ("MiniLM_Exp1_s44", "pred_score_s44"),
        ]),
    ]

    for ds_name, df_cur, model_cols in datasets_to_eval:
        y = df_cur["da_mean"].values.astype(float)
        g = df_cur["norm_source"].values
        lps = df_cur["language_pair"].values
        y_hat = oof_nuisance_predict(df_cur, LENGTH_FEATURES, True, y, g, reg_type="gbr")
        y_res = y - y_hat
        mae_nuis = float(np.mean(np.abs(y_res)))
        ss_res_nuis = float(np.sum(y_res ** 2))

        for mname, qcol in model_cols:
            q = df_cur[qcol].values.astype(float)
            q_hat = oof_nuisance_predict(df_cur, LENGTH_FEATURES, True, q, g, reg_type="gbr")
            q_res = q - q_hat

            r_res, p_res = stats.pearsonr(q_res, y_res)
            rho_res, _ = stats.spearmanr(q_res, y_res)

            # Incremental OOF prediction using Q_res to predict Y_res (5-fold grouped)
            gkf = GroupKFold(n_splits=5)
            y_pred_inc = np.zeros(len(df_cur), dtype=float)
            for tr, te in gkf.split(df_cur, y_res, groups=g):
                slope, inter = stats.linregress(q_res[tr], y_res[tr])[:2]
                y_pred_inc[te] = y_hat[te] + slope * q_res[te] + inter

            mae_inc = float(np.mean(np.abs(y - y_pred_inc)))
            ss_res_inc = float(np.sum((y - y_pred_inc) ** 2))
            inc_r2 = 1.0 - (ss_res_inc / ss_res_nuis)

            # Conditional permutation importance (shuffle Q_res within LP, measure MAE increase)
            rng = np.random.RandomState(42)
            perm_maes = []
            for _ in range(20):
                q_res_shuf = q_res.copy()
                for lp in np.unique(lps):
                    m = lps == lp
                    q_res_shuf[m] = rng.permutation(q_res_shuf[m])
                y_perm = np.zeros(len(df_cur), dtype=float)
                for tr, te in gkf.split(df_cur, y_res, groups=g):
                    slope, inter = stats.linregress(q_res[tr], y_res[tr])[:2]
                    y_perm[te] = y_hat[te] + slope * q_res_shuf[te] + inter
                perm_maes.append(float(np.mean(np.abs(y - y_perm))) - mae_inc)

            res_rows.append({
                "dataset": ds_name, "model": mname, "n": len(df_cur),
                "raw_pearson_r": round(float(stats.pearsonr(y, q)[0]), 4),
                "nuisance_mae": round(mae_nuis, 4),
                "nuisance_plus_Qres_mae": round(mae_inc, 4),
                "mae_gain_beyond_nuisance": round(mae_nuis - mae_inc, 4),
                "residual_pearson_r": round(float(r_res), 4),
                "residual_p": float(p_res),
                "residual_spearman_rho": round(float(rho_res), 4),
                "incremental_r2_over_nuisance": round(float(inc_r2), 4),
                "cond_perm_imp_mae": round(float(np.mean(perm_maes)), 4),
            })

            if ds_name == "val_1200_matched":
                for lp in sorted(np.unique(lps)):
                    m = lps == lp
                    lp_res_rows.append({
                        "model": mname, "language_pair": lp, "n": int(m.sum()),
                        "raw_r": round(float(stats.pearsonr(y[m], q[m])[0]), 4),
                        "residual_r": round(float(stats.pearsonr(y_res[m], q_res[m])[0]), 4),
                    })

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(RES_DIR / "residual_quality.csv", index=False)
    pd.DataFrame(lp_res_rows).to_csv(RES_DIR / "residual_per_language.csv", index=False)
    print("\n=== NATURAL HUMAN-SCORE RESIDUAL EVALUATION ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
