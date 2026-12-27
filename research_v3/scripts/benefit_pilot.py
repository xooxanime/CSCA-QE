"""
Phase G: Learnability Pilot (Nested Source-Grouped Cross-Fitting).

EXPLORATORY PILOT ONLY: val.parquet was previously used (1,000-row subset) for
checkpoint selection of v22_exp1_attn_focal_s42. Therefore, results below are
strictly exploratory cross-fitted evidence, NOT independent confirmatory proof.

Protocol (zero leakage within pilot):
- Outer 5-fold GroupKFold (grouped by `source` sentence).
- Within each outer training fold:
  - Inner 4-fold GroupKFold generates STRICTLY OUT-OF-FOLD correction predictions
    `Qc_inner_oof` (predicting residual Y - Qs from inference-time token features).
  - Benefit labels B_inner_oof = |Y - Qs| - |Y - Qc_inner_oof| are computed ONLY
    from out-of-fold correction predictions (never in-sample residuals!).
  - Fixed fusion weight alpha, learned sigmoid fusion weights, and benefit estimators
    (Ridge, LogisticRegression, GradientBoostingRegressor, small MLPRegressor) are fit
    strictly on outer-train.
  - Final correction model for outer-test is fit on all outer-train and applied to outer-test.
- Runs across 3 seeds (42, 43, 44) by varying source-group shuffle permutation before GroupKFold
  and estimator random_state.

Compares E1–E10 (+ E2b sent+len+LP recalibration control) on identical held-out IDs:
  E1: Original sentence prediction (Qs)
  E2: Sentence-only affine recalibration (a*Qs + b)
  E2b: Non-token recalibration (Qs + lengths + LP)
  E3: Fixed weighted fusion ((1-alpha)*Qs + alpha*Qc)
  E4: Always apply token correction (Qc)
  E5: Conventional learned sigmoid fusion (w(x) = sigmoid(z^T x + b))
  E6: Binary reliability selection (LogisticRegression: P(B>0) > 0.5)
  E7: Expected benefit regression (Ridge, GBR, MLP: predict B, use Qc if B_hat > 0)
  E8: Oracle selection (DIAGNOSTIC UPPER BOUND ONLY)
  E9: Benefit model WITHOUT token features (Qs + length + LP only)
  E10: Benefit model WITH shuffled token features (shuffled within LP x length-quartile!)

Outputs:
- research_v3/predictions/benefit_predictions.csv (seed 42 outer-test predictions)
- research_v3/results/benefit_pilot_results.csv (all 3 seeds + mean/std)
- research_v3/results/per_language_results.csv (per-language comparison, seed 42)
- research_v3/results/statistical_tests.csv (2,000 paired source-grouped bootstrap CIs)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "research_v3" / "predictions" / "token_features.csv"
PRED_DIR = ROOT / "research_v3" / "predictions"
RES_DIR = ROOT / "research_v3" / "results"
PRED_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_FEATURES = [
    "mean_bad_prob", "max_bad_prob", "min_bad_prob", "std_bad_prob",
    "top3_mean_bad_prob", "top5_mean_bad_prob",
    "mean_token_entropy", "max_token_entropy",
    "pred_bad_ratio_50", "longest_bad_span_50", "num_bad_spans_50",
    "pred_bad_ratio_25", "longest_bad_span_25", "num_bad_spans_25",
    "q10_bad_prob", "q25_bad_prob", "q50_bad_prob", "q75_bad_prob", "q90_bad_prob",
    "sqrt_mean_bad_prob", "conf_weighted_bad_prob",
    "sent_degrad_minus_mean_bad",
]

LENGTH_FEATURES = [
    "src_word_len", "mt_word_len", "src_mt_word_ratio",
    "src_subword_len", "mt_subword_len", "src_mt_subword_ratio", "mt_subword_per_word",
]

ALL_META_NUM = ["raw_pred_score"] + LENGTH_FEATURES + TOKEN_FEATURES
NOTOK_META_NUM = ["raw_pred_score"] + LENGTH_FEATURES


def make_pre(num_cols, use_lp=True):
    tr = [("num", StandardScaler(), num_cols)]
    if use_lp:
        tr.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"]))
    return ColumnTransformer(tr)


def fit_sigmoid_fusion(X_mat, qs, qc, y):
    """Fit w(x) = sigmoid(X w + b) minimizing smooth L1 + tiny L2 on (1-w)*qs + w*qc."""
    d = X_mat.shape[1]
    def obj(params):
        w = params[:d]
        b = params[d]
        z = np.clip(X_mat @ w + b, -15.0, 15.0)
        g = 1.0 / (1.0 + np.exp(-z))
        pred = (1.0 - g) * qs + g * qc
        err = pred - y
        # Smooth L1 (Huber beta=1.0)
        abs_e = np.abs(err)
        huber = np.where(abs_e < 1.0, 0.5 * err ** 2, abs_e - 0.5)
        return float(np.mean(huber) + 0.05 * np.sum(w ** 2))
    init = np.zeros(d + 1)
    res = optimize.minimize(obj, init, method="L-BFGS-B", options={"maxiter": 200})
    return res.x[:d], res.x[d]


def shuffle_tokens_stratified(df_part: pd.DataFrame, token_cols: list, rng: np.random.RandomState) -> pd.DataFrame:
    """Shuffle token columns within (language_pair, mt_length_quartile) strata."""
    out = df_part.copy()
    len_q = pd.qcut(out["mt_word_len"].rank(method="first"), q=4, labels=False)
    strata = out["language_pair"].astype(str) + "_" + len_q.astype(str)
    for _, idx in out.groupby(strata).groups.items():
        idx_arr = np.array(list(idx))
        if len(idx_arr) > 1:
            perm = rng.permutation(idx_arr)
            out.loc[idx_arr, token_cols] = out.loc[perm, token_cols].values
    return out


def compute_all_metrics(y, pred, qs, lps, oracle_sel=None, sel_flag=None):
    mae = float(np.mean(np.abs(y - pred)))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r, _ = stats.pearsonr(y, pred)
    rho, _ = stats.spearmanr(y, pred)
    lp_rs, lp_rhos = [], []
    for lp in np.unique(lps):
        m = lps == lp
        lp_rs.append(stats.pearsonr(y[m], pred[m])[0])
        lp_rhos.append(stats.spearmanr(y[m], pred[m])[0])
    orig_err = np.abs(y - qs)
    new_err = np.abs(y - pred)
    improv = orig_err - new_err
    pct_harm = float(100.0 * np.mean(improv < -1e-9))
    pct_help = float(100.0 * np.mean(improv > 1e-9))
    mean_improv = float(np.mean(improv))
    sel_acc = float(100.0 * np.mean(sel_flag == oracle_sel)) if (sel_flag is not None and oracle_sel is not None) else np.nan
    pct_use_qc = float(100.0 * np.mean(sel_flag)) if sel_flag is not None else np.nan
    return {
        "mae": mae, "rmse": rmse,
        "pearson_r": float(r), "spearman_rho": float(rho),
        "macro_pearson_r": float(np.mean(lp_rs)), "macro_spearman_rho": float(np.mean(lp_rhos)),
        "pct_beneficial": pct_help, "pct_harmful": pct_harm,
        "mean_improvement": mean_improv,
        "selection_accuracy_pct": sel_acc, "pct_selected_qc": pct_use_qc,
    }


def paired_group_bootstrap(y, pred_base, pred_cand, groups, B=2000, seed=42):
    """Source-grouped paired bootstrap (B=2000) for MAE(cand)-MAE(base) and r(cand)-r(base)."""
    rng = np.random.RandomState(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    G = len(uniq_g)
    g_idx = [[] for _ in range(G)]
    for i, g in enumerate(inv):
        g_idx[g].append(i)
    err_diff = np.abs(y - pred_cand) - np.abs(y - pred_base)
    g_sum = np.array([np.sum(err_diff[ix]) for ix in g_idx])
    g_cnt = np.array([len(ix) for ix in g_idx], dtype=float)
    obs_dmae = float(np.mean(err_diff))
    obs_dr = float(stats.pearsonr(y, pred_cand)[0] - stats.pearsonr(y, pred_base)[0])

    d_maes = np.empty(B)
    d_rs = np.empty(B)
    for b in range(B):
        draw = rng.randint(0, G, size=G)
        d_maes[b] = np.sum(g_sum[draw]) / np.sum(g_cnt[draw])
        ix = np.concatenate([g_idx[g] for g in draw])
        yb, pb, pc = y[ix], pred_base[ix], pred_cand[ix]
        if np.std(yb) > 1e-9 and np.std(pb) > 1e-9 and np.std(pc) > 1e-9:
            d_rs[b] = stats.pearsonr(yb, pc)[0] - stats.pearsonr(yb, pb)[0]
        else:
            d_rs[b] = np.nan
    dr_v = d_rs[~np.isnan(d_rs)]
    return {
        "obs_dmae": obs_dmae,
        "dmae_ci95_lo": float(np.percentile(d_maes, 2.5)),
        "dmae_ci95_hi": float(np.percentile(d_maes, 97.5)),
        "dmae_p_2s": float(2 * min(np.mean(d_maes <= 0), np.mean(d_maes >= 0))),
        "obs_dr": obs_dr,
        "dr_ci95_lo": float(np.percentile(dr_v, 2.5)),
        "dr_ci95_hi": float(np.percentile(dr_v, 97.5)),
        "dr_p_2s": float(2 * min(np.mean(dr_v <= 0), np.mean(dr_v >= 0))),
    }


def run_seed(df: pd.DataFrame, seed: int = 42, corrector_mode: str = "token_only"):
    rng = np.random.RandomState(seed)
    # Shuffle group order deterministically by seed
    uniq_sources = df["source"].unique()
    perm_map = {s: i for i, s in enumerate(rng.permutation(uniq_sources))}
    df = df.copy()
    df["group_id"] = df["source"].map(perm_map).values

    y = df["da_mean"].values.astype(float)
    qs = df["raw_pred_score"].values.astype(float)
    lps = df["language_pair"].values
    groups = df["group_id"].values
    resid = y - qs

    corr_cols = TOKEN_FEATURES if corrector_mode == "token_only" else (TOKEN_FEATURES + LENGTH_FEATURES)
    corr_use_lp = (corrector_mode != "token_only")

    N = len(df)
    preds = {k: np.zeros(N, dtype=float) for k in [
        "E1_original_Qs",
        "E2_sent_only_recal",
        "E2b_sent_len_lp_recal",
        "E3_fixed_fusion",
        "E4_always_correct_Qc",
        "E5_sigmoid_fusion",
        "E6_binary_logreg",
        "E7a_benefit_ridge",
        "E7b_benefit_gbr",
        "E7c_benefit_mlp",
        "E8_oracle_UPPER_BOUND",
        "E9a_benefit_ridge_notok",
        "E9b_benefit_gbr_notok",
        "E10a_benefit_ridge_shuffled",
        "E10b_benefit_gbr_shuffled",
    ]}
    sels = {k: np.zeros(N, dtype=int) for k in [
        "E6_binary_logreg", "E7a_benefit_ridge", "E7b_benefit_gbr", "E7c_benefit_mlp",
        "E8_oracle_UPPER_BOUND", "E9a_benefit_ridge_notok", "E9b_benefit_gbr_notok",
        "E10a_benefit_ridge_shuffled", "E10b_benefit_gbr_shuffled",
    ]}
    pred_benefits = {k: np.zeros(N, dtype=float) for k in ["E7a_benefit_ridge", "E7b_benefit_gbr", "E7c_benefit_mlp"]}
    actual_benefits = np.zeros(N, dtype=float)
    preds["E1_original_Qs"] = qs.copy()

    outer_gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, te_idx) in enumerate(outer_gkf.split(df, y, groups=groups)):
        df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
        df_te = df.iloc[te_idx].copy().reset_index(drop=True)
        y_tr, y_te = y[tr_idx], y[te_idx]
        qs_tr, qs_te = qs[tr_idx], qs[te_idx]
        g_tr = groups[tr_idx]
        resid_tr = resid[tr_idx]

        # ---- Step 1: Inner 4-fold source-grouped OOF correction on outer-train ----
        inner_gkf = GroupKFold(n_splits=4)
        qc_tr_oof = np.zeros(len(df_tr), dtype=float)
        for in_f, (i_tr, i_va) in enumerate(inner_gkf.split(df_tr, resid_tr, groups=g_tr)):
            pre_c = make_pre(corr_cols, use_lp=corr_use_lp)
            c_pipe = Pipeline([("pre", pre_c), ("reg", Ridge(alpha=100.0))])
            c_pipe.fit(df_tr.iloc[i_tr][corr_cols + (["language_pair"] if corr_use_lp else [])], resid_tr[i_tr])
            pr_va = c_pipe.predict(df_tr.iloc[i_va][corr_cols + (["language_pair"] if corr_use_lp else [])])
            qc_tr_oof[i_va] = np.clip(qs_tr[i_va] + pr_va, 0.0, 100.0)

        # Out-of-fold benefit labels inside outer-train
        B_tr_oof = np.abs(y_tr - qs_tr) - np.abs(y_tr - qc_tr_oof)
        B_tr_bin = (B_tr_oof > 0).astype(int)

        # ---- Step 2: Fit final corrector on outer-train, predict Qc on outer-test ----
        pre_c_full = make_pre(corr_cols, use_lp=corr_use_lp)
        c_full = Pipeline([("pre", pre_c_full), ("reg", Ridge(alpha=100.0))])
        c_cols_all = corr_cols + (["language_pair"] if corr_use_lp else [])
        c_full.fit(df_tr[c_cols_all], resid_tr)
        qc_te = np.clip(qs_te + c_full.predict(df_te[c_cols_all]), 0.0, 100.0)
        preds["E4_always_correct_Qc"][te_idx] = qc_te

        # Actual test benefit & oracle upper bound
        b_te = np.abs(y_te - qs_te) - np.abs(y_te - qc_te)
        actual_benefits[te_idx] = b_te
        o_sel = (b_te > 0).astype(int)
        sels["E8_oracle_UPPER_BOUND"][te_idx] = o_sel
        preds["E8_oracle_UPPER_BOUND"][te_idx] = np.where(o_sel == 1, qc_te, qs_te)

        # ---- E2: Sentence-only affine recalibration ----
        e2 = Pipeline([("pre", make_pre(["raw_pred_score"], False)), ("reg", Ridge(alpha=1.0))])
        e2.fit(df_tr[["raw_pred_score"]], y_tr)
        preds["E2_sent_only_recal"][te_idx] = np.clip(e2.predict(df_te[["raw_pred_score"]]), 0.0, 100.0)

        # ---- E2b: Non-token recalibration (Qs + len + LP) ----
        e2b_cols = NOTOK_META_NUM + ["language_pair"]
        e2b = Pipeline([("pre", make_pre(NOTOK_META_NUM, True)), ("reg", Ridge(alpha=10.0))])
        e2b.fit(df_tr[e2b_cols], y_tr)
        preds["E2b_sent_len_lp_recal"][te_idx] = np.clip(e2b.predict(df_te[e2b_cols]), 0.0, 100.0)

        # ---- E3: Fixed weighted fusion (alpha tuned strictly on outer-train OOF!) ----
        alphas = np.linspace(0.0, 1.0, 51)
        best_a = min(alphas, key=lambda a: np.mean(np.abs(y_tr - ((1.0 - a) * qs_tr + a * qc_tr_oof))))
        preds["E3_fixed_fusion"][te_idx] = (1.0 - best_a) * qs_te + best_a * qc_te

        # ---- Meta feature matrices ----
        meta_cols_full = ALL_META_NUM + ["language_pair"]
        meta_cols_notok = NOTOK_META_NUM + ["language_pair"]
        pre_full = make_pre(ALL_META_NUM, True)
        X_tr_full = pre_full.fit_transform(df_tr[meta_cols_full])
        X_te_full = pre_full.transform(df_te[meta_cols_full])

        pre_notok = make_pre(NOTOK_META_NUM, True)
        X_tr_notok = pre_notok.fit_transform(df_tr[meta_cols_notok])
        X_te_notok = pre_notok.transform(df_te[meta_cols_notok])

        # Shuffled token features (preserving LP x length quartile!)
        df_tr_shuf = shuffle_tokens_stratified(df_tr, TOKEN_FEATURES, np.random.RandomState(seed * 100 + fold))
        df_te_shuf = shuffle_tokens_stratified(df_te, TOKEN_FEATURES, np.random.RandomState(seed * 100 + fold + 50))
        pre_shuf = make_pre(ALL_META_NUM, True)
        X_tr_shuf = pre_shuf.fit_transform(df_tr_shuf[meta_cols_full])
        X_te_shuf = pre_shuf.transform(df_te_shuf[meta_cols_full])

        # ---- E5: Conventional learned sigmoid fusion ----
        w_sig, b_sig = fit_sigmoid_fusion(X_tr_full, qs_tr, qc_tr_oof, y_tr)
        g_te = 1.0 / (1.0 + np.exp(-np.clip(X_te_full @ w_sig + b_sig, -15.0, 15.0)))
        preds["E5_sigmoid_fusion"][te_idx] = (1.0 - g_te) * qs_te + g_te * qc_te

        # ---- E6: Binary reliability selection (LogisticRegression) ----
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed + fold)
        clf.fit(X_tr_full, B_tr_bin)
        sel_e6 = (clf.predict_proba(X_te_full)[:, 1] >= 0.5).astype(int)
        sels["E6_binary_logreg"][te_idx] = sel_e6
        preds["E6_binary_logreg"][te_idx] = np.where(sel_e6 == 1, qc_te, qs_te)

        # ---- E7: Expected benefit regression (Ridge, GBR, MLP) ----
        r_ben = Ridge(alpha=50.0)
        r_ben.fit(X_tr_full, B_tr_oof)
        bh_r = r_ben.predict(X_te_full)
        pred_benefits["E7a_benefit_ridge"][te_idx] = bh_r
        sels["E7a_benefit_ridge"][te_idx] = (bh_r > 0).astype(int)
        preds["E7a_benefit_ridge"][te_idx] = np.where(bh_r > 0, qc_te, qs_te)

        g_ben = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, subsample=0.8, random_state=seed + fold)
        g_ben.fit(X_tr_full, B_tr_oof)
        bh_g = g_ben.predict(X_te_full)
        pred_benefits["E7b_benefit_gbr"][te_idx] = bh_g
        sels["E7b_benefit_gbr"][te_idx] = (bh_g > 0).astype(int)
        preds["E7b_benefit_gbr"][te_idx] = np.where(bh_g > 0, qc_te, qs_te)

        m_ben = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300, early_stopping=True, random_state=seed + fold)
        m_ben.fit(X_tr_full, B_tr_oof)
        bh_m = m_ben.predict(X_te_full)
        pred_benefits["E7c_benefit_mlp"][te_idx] = bh_m
        sels["E7c_benefit_mlp"][te_idx] = (bh_m > 0).astype(int)
        preds["E7c_benefit_mlp"][te_idx] = np.where(bh_m > 0, qc_te, qs_te)

        # ---- E9: Benefit model WITHOUT token features ----
        r_nt = Ridge(alpha=50.0)
        r_nt.fit(X_tr_notok, B_tr_oof)
        bh_rnt = r_nt.predict(X_te_notok)
        sels["E9a_benefit_ridge_notok"][te_idx] = (bh_rnt > 0).astype(int)
        preds["E9a_benefit_ridge_notok"][te_idx] = np.where(bh_rnt > 0, qc_te, qs_te)

        g_nt = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, subsample=0.8, random_state=seed + fold)
        g_nt.fit(X_tr_notok, B_tr_oof)
        bh_gnt = g_nt.predict(X_te_notok)
        sels["E9b_benefit_gbr_notok"][te_idx] = (bh_gnt > 0).astype(int)
        preds["E9b_benefit_gbr_notok"][te_idx] = np.where(bh_gnt > 0, qc_te, qs_te)

        # ---- E10: Benefit model WITH shuffled token features ----
        r_sh = Ridge(alpha=50.0)
        r_sh.fit(X_tr_shuf, B_tr_oof)
        bh_rsh = r_sh.predict(X_te_shuf)
        sels["E10a_benefit_ridge_shuffled"][te_idx] = (bh_rsh > 0).astype(int)
        preds["E10a_benefit_ridge_shuffled"][te_idx] = np.where(bh_rsh > 0, qc_te, qs_te)

        g_sh = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, subsample=0.8, random_state=seed + fold)
        g_sh.fit(X_tr_shuf, B_tr_oof)
        bh_gsh = g_sh.predict(X_te_shuf)
        sels["E10b_benefit_gbr_shuffled"][te_idx] = (bh_gsh > 0).astype(int)
        preds["E10b_benefit_gbr_shuffled"][te_idx] = np.where(bh_gsh > 0, qc_te, qs_te)

    # Metrics for this seed
    o_sel_all = sels["E8_oracle_UPPER_BOUND"]
    rows = []
    for k, p_arr in preds.items():
        m = compute_all_metrics(y, p_arr, qs, lps, oracle_sel=o_sel_all, sel_flag=sels.get(k))
        row = {"corrector_mode": corrector_mode, "seed": seed, "method": k}
        row.update({mk: round(mv, 4) if not np.isnan(mv) else np.nan for mk, mv in m.items()})
        rows.append(row)

    return rows, preds, pred_benefits, actual_benefits, sels


def main():
    df = pd.read_csv(IN_CSV)
    df = df[df["has_da"] & df["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    y = df["da_mean"].values.astype(float)
    qs = df["raw_pred_score"].values.astype(float)
    lps = df["language_pair"].values
    groups = df["source"].astype(str).values

    print(f"Running nested source-grouped benefit pilot on {len(df)} valid-DA val rows ({df['source'].nunique()} unique sources)")
    all_rows = []
    s42_pack = None

    for seed in [42, 43, 44]:
        rows, preds, pben, aben, sels = run_seed(df, seed=seed, corrector_mode="token_only")
        all_rows.extend(rows)
        if seed == 42:
            s42_pack = (preds, pben, aben, sels)
        print(f"\n=== Seed {seed} (corrector=token_only Ridge) ===")
        for r in rows:
            print(f"  {r['method']:28s} | MAE={r['mae']:.3f} | r={r['pearson_r']:.4f} | rho={r['spearman_rho']:.4f} | Harm%={r['pct_harmful']:5.1f} | SelAcc%={str(r['selection_accuracy_pct']):>6s} | Qc%={str(r['pct_selected_qc']):>5s}")

    # Save benefit_pilot_results.csv + summary mean/std across 3 seeds
    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(RES_DIR / "benefit_pilot_results.csv", index=False)

    agg = res_df.groupby("method")[["mae", "rmse", "pearson_r", "spearman_rho", "macro_pearson_r", "pct_harmful", "mean_improvement", "selection_accuracy_pct", "pct_selected_qc"]].agg(["mean", "std"]).round(4)
    print("\n=== 3-SEED MEAN ± STD SUMMARY (corrector=token_only Ridge) ===")
    for method in res_df["method"].drop_duplicates().tolist():
        sub = res_df[res_df["method"] == method]
        print(f"  {method:28s} | MAE={sub['mae'].mean():.3f}±{sub['mae'].std():.3f} | r={sub['pearson_r'].mean():.4f}±{sub['pearson_r'].std():.4f} | Macro-r={sub['macro_pearson_r'].mean():.4f}±{sub['macro_pearson_r'].std():.4f} | Harm%={sub['pct_harmful'].mean():.1f}")

    # Save benefit_predictions.csv (seed 42)
    preds42, pben42, aben42, sels42 = s42_pack
    b_out = pd.DataFrame({
        "uid": df["uid"], "source": df["source"], "language_pair": df["language_pair"], "axis_a4": df["axis_a4"],
        "da_mean": y, "actual_benefit": aben42,
        "pred_benefit_ridge": pben42["E7a_benefit_ridge"],
        "pred_benefit_gbr": pben42["E7b_benefit_gbr"],
        "pred_benefit_mlp": pben42["E7c_benefit_mlp"],
    })
    for k, arr in preds42.items():
        b_out[f"pred_{k}"] = arr
    b_out.to_csv(PRED_DIR / "benefit_predictions.csv", index=False)

    # Benefit prediction correlation (does B_hat actually correlate with actual B?)
    print("\n=== BENEFIT PREDICTABILITY (Seed 42: pred_benefit vs actual_benefit) ===")
    for name, arr in pben42.items():
        r_b, p_b = stats.pearsonr(aben42, arr)
        rho_b, sp_b = stats.spearmanr(aben42, arr)
        print(f"  {name}: Pearson r={r_b:+.4f} (p={p_b:.4g}) | Spearman rho={rho_b:+.4f} (p={sp_b:.4g})")

    # Per-language comparison (Seed 42) for key methods
    key_m = ["E1_original_Qs", "E2_sent_only_recal", "E2b_sent_len_lp_recal", "E3_fixed_fusion",
             "E4_always_correct_Qc", "E5_sigmoid_fusion", "E6_binary_logreg",
             "E7a_benefit_ridge", "E7b_benefit_gbr", "E8_oracle_UPPER_BOUND", "E9a_benefit_ridge_notok", "E10a_benefit_ridge_shuffled"]
    lp_rows = []
    for lp in np.unique(lps):
        mask = lps == lp
        for k in key_m:
            m = compute_all_metrics(y[mask], preds42[k][mask], qs[mask], lps[mask])
            lp_rows.append({"language_pair": lp, "n": int(mask.sum()), "method": k, **{mk: round(mv, 4) for mk, mv in m.items() if not np.isnan(mv)}})
    pd.DataFrame(lp_rows).to_csv(RES_DIR / "per_language_results.csv", index=False)

    # Paired source-grouped bootstrap tests (B=2000, Seed 42)
    comparisons = [
        ("E4_always_correct_Qc", "E1_original_Qs"),
        ("E7a_benefit_ridge", "E1_original_Qs"),
        ("E7b_benefit_gbr", "E1_original_Qs"),
        ("E7a_benefit_ridge", "E2_sent_only_recal"),
        ("E7b_benefit_gbr", "E2_sent_only_recal"),
        ("E7a_benefit_ridge", "E2b_sent_len_lp_recal"),
        ("E7b_benefit_gbr", "E2b_sent_len_lp_recal"),
        ("E7a_benefit_ridge", "E3_fixed_fusion"),
        ("E7b_benefit_gbr", "E3_fixed_fusion"),
        ("E7a_benefit_ridge", "E4_always_correct_Qc"),
        ("E7a_benefit_ridge", "E5_sigmoid_fusion"),
        ("E7b_benefit_gbr", "E5_sigmoid_fusion"),
        ("E7a_benefit_ridge", "E9a_benefit_ridge_notok"),
        ("E7b_benefit_gbr", "E9b_benefit_gbr_notok"),
        ("E7a_benefit_ridge", "E10a_benefit_ridge_shuffled"),
        ("E7b_benefit_gbr", "E10b_benefit_gbr_shuffled"),
        ("E6_binary_logreg", "E1_original_Qs"),
        ("E6_binary_logreg", "E3_fixed_fusion"),
        ("E2b_sent_len_lp_recal", "E2_sent_only_recal"),
    ]
    st_rows = []
    print("\n=== PAIRED SOURCE-GROUPED BOOTSTRAP TESTS (B=2000, Seed 42) ===")
    for cand, base in comparisons:
        res = paired_group_bootstrap(y, preds42[base], preds42[cand], groups, B=2000, seed=42)
        st_rows.append({"candidate": cand, "baseline": base, **{k: round(v, 4) for k, v in res.items()}})
        print(f"  {cand:28s} vs {base:25s} | dMAE={res['obs_dmae']:+.3f} [{res['dmae_ci95_lo']:+.3f},{res['dmae_ci95_hi']:+.3f}] p={res['dmae_p_2s']:.4f} | dr={res['obs_dr']:+.4f} p={res['dr_p_2s']:.4f}")
    pd.DataFrame(st_rows).to_csv(RES_DIR / "statistical_tests.csv", index=False)


if __name__ == "__main__":
    main()
