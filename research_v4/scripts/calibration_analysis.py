"""
Phase 2 - Section 2: Calibration Analysis (C0-C14 + Leave-One-Language-Out).

Uses identical source-grouped 5-fold CV (grouped by normalized source) on
val.parquet (3,050 valid DA rows, 2,956 unique sources) from
research_v3/predictions/token_features.csv.

Models evaluated (all preprocessing/calibrators fit strictly on training folds):
  C0: Global mean prediction
  C1: Global median prediction
  C2: Language-pair mean prediction
  C3: Language-pair median prediction
  C4: Source and target length only (Ridge & GBR)
  C5: Language pair plus length features only (Ridge & GBR)
  C6: Original MiniLM sentence prediction only (raw Qs)
  C7: Global affine calibration of MiniLM predictions (OLS a*Qs + b)
  C8: Per-language affine calibration (OLS a_lp*Qs + b_lp)
  C9: MiniLM prediction plus language pair (Ridge & GBR)
  C10: MiniLM prediction plus length features (Ridge & GBR)
  C11: MiniLM prediction plus length and language pair (Ridge & GBR)
  C12: MiniLM prediction plus token features (Ridge & GBR)
  C13: MiniLM prediction plus token features, length, and language pair (Ridge & GBR)
  C14: Hierarchical partial-pooling calibration (global affine + L2-regularized LP delta_a, delta_b)

Also runs Leave-One-Language-Out (LOLO) evaluation for C6, C7, C8/C14 (with global fallback),
C10, and C11 (with unseen LP fallback).

Outputs:
  research_v4/results/calibration_comparison.csv
  research_v4/results/per_language_metrics.csv
  research_v4/results/statistical_tests.csv
  research_v4/results/lolo_calibration.csv
  research_v4/predictions/calibration_oof_predictions.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "research_v3" / "predictions" / "token_features.csv"
RES_DIR = ROOT / "research_v4" / "results"
PRED_DIR = ROOT / "research_v4" / "predictions"
RES_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

LENGTH_FEATURES = [
    "src_word_len", "mt_word_len", "src_mt_word_ratio",
    "src_subword_len", "mt_subword_len", "src_mt_subword_ratio", "mt_subword_per_word",
]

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


def within_lp_centered_corr(y, pred, lps):
    """Pooled Pearson r after centering both y and pred within each language pair."""
    yc = np.zeros_like(y, dtype=float)
    pc = np.zeros_like(pred, dtype=float)
    for lp in np.unique(lps):
        m = lps == lp
        yc[m] = y[m] - np.mean(y[m])
        pc[m] = pred[m] - np.mean(pred[m])
    if np.std(yc) < 1e-12 or np.std(pc) < 1e-12:
        return 0.0
    return float(stats.pearsonr(yc, pc)[0])


def compute_metrics(y, pred, lps):
    mae = float(np.mean(np.abs(y - pred)))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r = float(stats.pearsonr(y, pred)[0]) if np.std(pred) > 1e-9 else 0.0
    rho = float(stats.spearmanr(y, pred)[0]) if np.std(pred) > 1e-9 else 0.0
    lp_rs, lp_rhos = [], []
    for lp in np.unique(lps):
        m = lps == lp
        lp_rs.append(float(stats.pearsonr(y[m], pred[m])[0]) if np.std(pred[m]) > 1e-9 else 0.0)
        lp_rhos.append(float(stats.spearmanr(y[m], pred[m])[0]) if np.std(pred[m]) > 1e-9 else 0.0)
    w_r = within_lp_centered_corr(y, pred, lps)
    slope, intercept = (stats.linregress(pred, y)[:2] if np.std(pred) > 1e-9 else (0.0, float(np.mean(y))))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pooled_pearson_r": round(r, 4),
        "pooled_spearman_rho": round(rho, 4),
        "macro_pearson_r": round(float(np.mean(lp_rs)), 4),
        "macro_spearman_rho": round(float(np.mean(lp_rhos)), 4),
        "within_lp_centered_r": round(w_r, 4),
        "pred_std": round(float(np.std(pred)), 4),
        "pred_var": round(float(np.var(pred)), 4),
        "cal_slope": round(float(slope), 4),
        "cal_intercept": round(float(intercept), 4),
    }


def fit_hierarchical_partial_pooling(qs_tr, y_tr, lp_tr, l2_reg=25.0):
    """
    Hierarchical partial-pooling affine calibration:
      y_hat = (a0 + da_lp) * qs_z + (b0 + db_lp)
    where qs_z = (qs - mu_qs) / std_qs, and da_lp, db_lp are L2-regularized toward 0.
    """
    mu_q = float(np.mean(qs_tr))
    sd_q = float(max(np.std(qs_tr), 1e-6))
    qz = (qs_tr - mu_q) / sd_q
    lps = sorted(np.unique(lp_tr))
    lp_map = {lp: i for i, lp in enumerate(lps)}
    K = len(lps)
    idx_lp = np.array([lp_map[lp] for lp in lp_tr])

    # Ridge closed-form on [1, qz, onehot_lp, onehot_lp * qz] with penalty only on LP deviations
    N = len(y_tr)
    X = np.zeros((N, 2 + 2 * K), dtype=float)
    X[:, 0] = 1.0
    X[:, 1] = qz
    for i in range(N):
        k = idx_lp[i]
        X[i, 2 + k] = 1.0
        X[i, 2 + K + k] = qz[i]

    P = np.zeros((2 + 2 * K, 2 + 2 * K), dtype=float)
    for k in range(K):
        P[2 + k, 2 + k] = l2_reg
        P[2 + K + k, 2 + K + k] = l2_reg
    # Tiny ridge on global params for numerical stability
    P[0, 0] = 1e-4
    P[1, 1] = 1e-4
    theta = np.linalg.solve(X.T @ X + P, X.T @ y_tr)

    def predict_fn(qs_te, lp_te):
        qzt = (qs_te - mu_q) / sd_q
        out = theta[0] + theta[1] * qzt
        for i, lp in enumerate(lp_te):
            if lp in lp_map:
                k = lp_map[lp]
                out[i] += theta[2 + k] + theta[2 + K + k] * qzt[i]
        return np.clip(out, 0.0, 100.0)

    return predict_fn, theta


def make_reg_pipe(num_cols, use_lp, reg_type, seed=42):
    tr = []
    if num_cols:
        tr.append(("num", StandardScaler(), num_cols))
    if use_lp:
        tr.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"]))
    pre = ColumnTransformer(tr)
    if reg_type == "ridge":
        reg = Ridge(alpha=10.0)
    elif reg_type == "gbr":
        reg = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
    else:
        raise ValueError(reg_type)
    return Pipeline([("pre", pre), ("reg", reg)])


def paired_group_bootstrap(y, pred_base, pred_cand, groups, B=2000, seed=42):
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
        "obs_dmae": round(obs_dmae, 4),
        "dmae_ci95_lo": round(float(np.percentile(d_maes, 2.5)), 4),
        "dmae_ci95_hi": round(float(np.percentile(d_maes, 97.5)), 4),
        "dmae_p_2s": round(float(2 * min(np.mean(d_maes <= 0), np.mean(d_maes >= 0))), 4),
        "obs_dr": round(obs_dr, 4),
        "dr_ci95_lo": round(float(np.percentile(dr_v, 2.5)), 4),
        "dr_ci95_hi": round(float(np.percentile(dr_v, 97.5)), 4),
        "dr_p_2s": round(float(2 * min(np.mean(dr_v <= 0), np.mean(dr_v >= 0))), 4),
    }


def main():
    df = pd.read_csv(IN_CSV)
    df = df[df["has_da"] & df["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    # Normalized source grouping
    df["norm_source"] = df["source"].astype(str).str.strip().str.lower()
    y = df["da_mean"].values.astype(float)
    qs = df["raw_pred_score"].values.astype(float)
    lps = df["language_pair"].values
    groups = df["norm_source"].values
    N = len(df)
    print(f"Calibration Analysis on N={N} valid-DA val rows ({df['norm_source'].nunique()} unique normalized sources)")

    models = [
        "C0_global_mean",
        "C1_global_median",
        "C2_lp_mean",
        "C3_lp_median",
        "C4_len_only_ridge",
        "C4_len_only_gbr",
        "C5_lp_len_ridge",
        "C5_lp_len_gbr",
        "C6_orig_Qs",
        "C7_global_affine_Qs",
        "C8_per_lp_affine_Qs",
        "C9_Qs_lp_ridge",
        "C9_Qs_lp_gbr",
        "C10_Qs_len_ridge",
        "C10_Qs_len_gbr",
        "C11_Qs_len_lp_ridge",
        "C11_Qs_len_lp_gbr",
        "C12_Qs_tok_ridge",
        "C12_Qs_tok_gbr",
        "C13_Qs_tok_len_lp_ridge",
        "C13_Qs_tok_len_lp_gbr",
        "C14_hier_partial_pool",
    ]
    oof = {m: np.zeros(N, dtype=float) for m in models}
    oof["C6_orig_Qs"] = qs.copy()

    gkf = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(gkf.split(df, y, groups=groups)):
        df_tr, df_te = df.iloc[tr], df.iloc[te]
        y_tr, lp_tr, qs_tr = y[tr], lps[tr], qs[tr]
        lp_te, qs_te = lps[te], qs[te]

        # C0, C1
        oof["C0_global_mean"][te] = np.mean(y_tr)
        oof["C1_global_median"][te] = np.median(y_tr)

        # C2, C3
        lp_means = {lp: float(np.mean(y_tr[lp_tr == lp])) for lp in np.unique(lp_tr)}
        lp_meds = {lp: float(np.median(y_tr[lp_tr == lp])) for lp in np.unique(lp_tr)}
        g_mean, g_med = float(np.mean(y_tr)), float(np.median(y_tr))
        oof["C2_lp_mean"][te] = [lp_means.get(lp, g_mean) for lp in lp_te]
        oof["C3_lp_median"][te] = [lp_meds.get(lp, g_med) for lp in lp_te]

        # C7: Global affine
        a_g, b_g = stats.linregress(qs_tr, y_tr)[:2]
        oof["C7_global_affine_Qs"][te] = np.clip(a_g * qs_te + b_g, 0.0, 100.0)

        # C8: Per-LP affine
        lp_ab = {}
        for lp in np.unique(lp_tr):
            m = lp_tr == lp
            lp_ab[lp] = stats.linregress(qs_tr[m], y_tr[m])[:2]
        for i, idx in enumerate(te):
            a_l, b_l = lp_ab.get(lp_te[i], (a_g, b_g))
            oof["C8_per_lp_affine_Qs"][idx] = np.clip(a_l * qs_te[i] + b_l, 0.0, 100.0)

        # C14: Hierarchical partial-pooling
        pred_hier, _ = fit_hierarchical_partial_pooling(qs_tr, y_tr, lp_tr, l2_reg=25.0)
        oof["C14_hier_partial_pool"][te] = pred_hier(qs_te, lp_te)

        # Sklearn pipelines for C4, C5, C9, C10, C11, C12, C13
        specs = [
            ("C4_len_only", LENGTH_FEATURES, False),
            ("C5_lp_len", LENGTH_FEATURES, True),
            ("C9_Qs_lp", ["raw_pred_score"], True),
            ("C10_Qs_len", ["raw_pred_score"] + LENGTH_FEATURES, False),
            ("C11_Qs_len_lp", ["raw_pred_score"] + LENGTH_FEATURES, True),
            ("C12_Qs_tok", ["raw_pred_score"] + TOKEN_FEATURES, False),
            ("C13_Qs_tok_len_lp", ["raw_pred_score"] + TOKEN_FEATURES + LENGTH_FEATURES, True),
        ]
        for base_name, num_cols, use_lp in specs:
            cols = num_cols + (["language_pair"] if use_lp else [])
            for rtype in ["ridge", "gbr"]:
                pipe = make_reg_pipe(num_cols, use_lp, rtype, seed=42 + fold)
                pipe.fit(df_tr[cols], y_tr)
                oof[f"{base_name}_{rtype}"][te] = np.clip(pipe.predict(df_te[cols]), 0.0, 100.0)

    # Overall metrics table
    comp_rows = []
    for m in models:
        met = compute_metrics(y, oof[m], lps)
        comp_rows.append({"model": m, **met})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RES_DIR / "calibration_comparison.csv", index=False)
    print("\n=== C0-C14 CALIBRATION COMPARISON (5-Fold Source-Grouped CV, N=3,050) ===")
    print(comp_df[["model", "mae", "rmse", "pooled_pearson_r", "macro_pearson_r", "within_lp_centered_r", "pred_std"]].to_string(index=False))

    # Per-language metrics for all models
    lp_rows = []
    for lp in sorted(np.unique(lps)):
        m = lps == lp
        for mname in models:
            p = oof[mname][m]
            ym = y[m]
            r_l = float(stats.pearsonr(ym, p)[0]) if np.std(p) > 1e-9 else 0.0
            rho_l = float(stats.spearmanr(ym, p)[0]) if np.std(p) > 1e-9 else 0.0
            mae_l = float(np.mean(np.abs(ym - p)))
            lp_rows.append({"language_pair": lp, "n": int(m.sum()), "model": mname, "mae": round(mae_l, 4), "pearson_r": round(r_l, 4), "spearman_rho": round(rho_l, 4)})
    pd.DataFrame(lp_rows).to_csv(RES_DIR / "per_language_metrics.csv", index=False)

    # Paired bootstrap statistical tests with Holm-Bonferroni correction
    pairs = [
        ("C7_global_affine_Qs", "C6_orig_Qs"),
        ("C8_per_lp_affine_Qs", "C7_global_affine_Qs"),
        ("C9_Qs_lp_ridge", "C7_global_affine_Qs"),
        ("C10_Qs_len_ridge", "C7_global_affine_Qs"),
        ("C11_Qs_len_lp_ridge", "C9_Qs_lp_ridge"),
        ("C11_Qs_len_lp_ridge", "C5_lp_len_ridge"),
        ("C11_Qs_len_lp_gbr", "C5_lp_len_gbr"),
        ("C11_Qs_len_lp_gbr", "C8_per_lp_affine_Qs"),
        ("C13_Qs_tok_len_lp_ridge", "C11_Qs_len_lp_ridge"),
        ("C13_Qs_tok_len_lp_gbr", "C11_Qs_len_lp_gbr"),
        ("C14_hier_partial_pool", "C8_per_lp_affine_Qs"),
        ("C5_lp_len_gbr", "C2_lp_mean"),
    ]
    st_rows = []
    for cand, base in pairs:
        res = paired_group_bootstrap(y, oof[base], oof[cand], groups, B=2000, seed=42)
        st_rows.append({"candidate": cand, "baseline": base, **res})
    st_df = pd.DataFrame(st_rows)
    # Holm-Bonferroni on dmae_p_2s
    pvals = st_df["dmae_p_2s"].values
    order = np.argsort(pvals)
    holm = np.zeros_like(pvals)
    m_tests = len(pvals)
    for rank, idx in enumerate(order):
        holm[idx] = min(1.0, pvals[idx] * (m_tests - rank))
    st_df["dmae_p_holm"] = np.round(holm, 4)
    st_df.to_csv(RES_DIR / "statistical_tests.csv", index=False)
    print("\n=== PAIRED SOURCE-GROUPED BOOTSTRAP TESTS (Holm-Bonferroni) ===")
    print(st_df[["candidate", "baseline", "obs_dmae", "dmae_ci95_lo", "dmae_ci95_hi", "dmae_p_holm", "obs_dr"]].to_string(index=False))

    # Leave-One-Language-Out (LOLO) Calibration Evaluation
    lolo_rows = []
    for held_lp in sorted(np.unique(lps)):
        tr = lps != held_lp
        te = lps == held_lp
        y_tr, y_te = y[tr], y[te]
        qs_tr, qs_te = qs[tr], qs[te]
        lp_tr = lps[tr]

        a_g, b_g = stats.linregress(qs_tr, y_tr)[:2]
        p_c6 = qs_te
        p_c7 = np.clip(a_g * qs_te + b_g, 0.0, 100.0)
        pred_hier, _ = fit_hierarchical_partial_pooling(qs_tr, y_tr, lp_tr, l2_reg=25.0)
        p_c14 = pred_hier(qs_te, lps[te])  # falls back to global theta[0] + theta[1]*qz

        p_c10_r = make_reg_pipe(["raw_pred_score"] + LENGTH_FEATURES, False, "ridge").fit(df.iloc[tr][["raw_pred_score"] + LENGTH_FEATURES], y_tr).predict(df.iloc[te][["raw_pred_score"] + LENGTH_FEATURES])
        p_c11_r = make_reg_pipe(["raw_pred_score"] + LENGTH_FEATURES, True, "ridge").fit(df.iloc[tr][["raw_pred_score"] + LENGTH_FEATURES + ["language_pair"]], y_tr).predict(df.iloc[te][["raw_pred_score"] + LENGTH_FEATURES + ["language_pair"]])
        p_c5_g = make_reg_pipe(LENGTH_FEATURES, True, "gbr").fit(df.iloc[tr][LENGTH_FEATURES + ["language_pair"]], y_tr).predict(df.iloc[te][LENGTH_FEATURES + ["language_pair"]])
        p_c11_g = make_reg_pipe(["raw_pred_score"] + LENGTH_FEATURES, True, "gbr").fit(df.iloc[tr][["raw_pred_score"] + LENGTH_FEATURES + ["language_pair"]], y_tr).predict(df.iloc[te][["raw_pred_score"] + LENGTH_FEATURES + ["language_pair"]])

        for mname, parr in [
            ("LOLO_C6_orig_Qs", p_c6),
            ("LOLO_C7_global_affine", p_c7),
            ("LOLO_C14_hier_fallback", p_c14),
            ("LOLO_C10_Qs_len_ridge", np.clip(p_c10_r, 0, 100)),
            ("LOLO_C11_Qs_len_lp_ridge", np.clip(p_c11_r, 0, 100)),
            ("LOLO_C5_len_lp_gbr", np.clip(p_c5_g, 0, 100)),
            ("LOLO_C11_Qs_len_lp_gbr", np.clip(p_c11_g, 0, 100)),
        ]:
            lolo_rows.append({
                "held_out_lp": held_lp, "n": int(te.sum()), "model": mname,
                "mae": round(float(np.mean(np.abs(y_te - parr))), 4),
                "pearson_r": round(float(stats.pearsonr(y_te, parr)[0]), 4),
            })
    lolo_df = pd.DataFrame(lolo_rows)
    lolo_df.to_csv(RES_DIR / "lolo_calibration.csv", index=False)
    print("\n=== LEAVE-ONE-LANGUAGE-OUT (LOLO) MEAN MAE & PEARSON ACROSS 6 LPs ===")
    print(lolo_df.groupby("model")[["mae", "pearson_r"]].mean().round(4).to_string())

    # Save OOF predictions
    out_oof = pd.DataFrame({"uid": df["uid"], "language_pair": lps, "da_mean": y})
    for m in models:
        out_oof[m] = oof[m]
    out_oof.to_csv(PRED_DIR / "calibration_oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
