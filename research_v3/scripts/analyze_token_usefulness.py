"""
Phase E (Part 2): Token Feature Usefulness Analysis.

Strictly uses val.parquet (3,050 valid DA rows) with source-grouped 5-fold CV.
Evaluates:
1. Univariate correlations (Pearson, Spearman) with:
   - human DA score (da_mean)
   - signed sentence residual (da_mean - raw_pred_score)
   - absolute prediction error (|da_mean - raw_pred_score|)
2. Partial correlations controlling for Qs (raw_pred_score) AND language-pair dummies.
3. Per-language correlations for key token features.
4. Held-out Model A / B / C / D comparison (Ridge, Random Forest, Gradient Boosting)
   with identical source-grouped 5-fold splits & fair inner tuning.
5. Held-out permutation importance (Ridge & GBR).
6. Paired source-grouped bootstrap 95% CIs (B=2,000) for Model D vs B and C vs A.

Outputs:
- research_v3/results/feature_analysis.csv
- research_v3/results/token_model_comparison.csv
- research_v3/results/token_per_language_corrs.csv
- research_v3/results/token_permutation_importance.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "research_v3" / "predictions" / "token_features.csv"
RES_DIR = ROOT / "research_v3" / "results"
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

SENT_FEATURE = ["raw_pred_score"]
LP_FEATURE = ["language_pair"]


def residualize(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """OLS residuals of y regressed on Z (with intercept)."""
    Zc = np.column_stack([np.ones(len(Z)), Z])
    beta, _, _, _ = np.linalg.lstsq(Zc, y, rcond=None)
    return y - Zc @ beta


def partial_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray):
    rx = residualize(x, Z)
    ry = residualize(y, Z)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0
    return stats.pearsonr(rx, ry)


def grouped_bootstrap_mae_diff(y_true, pred_a, pred_b, groups, B=2000, seed=42):
    """Source-grouped paired bootstrap for MAE(b) - MAE(a) and r(b) - r(a). Negative MAE diff = b better."""
    rng = np.random.RandomState(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    G = len(uniq_g)
    # Map group id -> list of indices
    g_idx = [[] for _ in range(G)]
    for i, g in enumerate(inv):
        g_idx[g].append(i)
    err_a = np.abs(y_true - pred_a)
    err_b = np.abs(y_true - pred_b)
    obs_dmae = float(np.mean(err_b) - np.mean(err_a))
    obs_dr = float(stats.pearsonr(y_true, pred_b)[0] - stats.pearsonr(y_true, pred_a)[0])

    # Fast group-sum arrays for MAE
    g_err_diff_sum = np.array([np.sum(err_b[ix] - err_a[ix]) for ix in g_idx])
    g_cnt = np.array([len(ix) for ix in g_idx], dtype=float)

    d_maes = np.empty(B)
    d_rs = np.empty(B)
    for b in range(B):
        draw = rng.randint(0, G, size=G)
        d_maes[b] = np.sum(g_err_diff_sum[draw]) / np.sum(g_cnt[draw])
        idx_b = np.concatenate([g_idx[g] for g in draw])
        yb = y_true[idx_b]
        pa = pred_a[idx_b]
        pb = pred_b[idx_b]
        if np.std(yb) > 1e-9 and np.std(pa) > 1e-9 and np.std(pb) > 1e-9:
            d_rs[b] = stats.pearsonr(yb, pb)[0] - stats.pearsonr(yb, pa)[0]
        else:
            d_rs[b] = np.nan

    p_mae = float(2 * min(np.mean(d_maes <= 0), np.mean(d_maes >= 0)))
    d_rs_v = d_rs[~np.isnan(d_rs)]
    p_r = float(2 * min(np.mean(d_rs_v <= 0), np.mean(d_rs_v >= 0)))
    return {
        "obs_dmae": obs_dmae,
        "ci_dmae_lo": float(np.percentile(d_maes, 2.5)),
        "ci_dmae_hi": float(np.percentile(d_maes, 97.5)),
        "p_dmae_2s": p_mae,
        "obs_dr": obs_dr,
        "ci_dr_lo": float(np.percentile(d_rs_v, 2.5)),
        "ci_dr_hi": float(np.percentile(d_rs_v, 97.5)),
        "p_dr_2s": p_r,
    }


def make_preprocessor(num_cols, use_lp=False):
    transformers = [("num", StandardScaler(), num_cols)]
    if use_lp:
        transformers.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), LP_FEATURE))
    return ColumnTransformer(transformers)


def eval_feature_set(df, num_cols, use_lp, model_type, groups, y, n_splits=5, seed=42):
    gkf = GroupKFold(n_splits=n_splits)
    cols = num_cols + (LP_FEATURE if use_lp else [])
    X = df[cols].copy()
    oof = np.zeros(len(df), dtype=float)
    perm_importances = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr = groups[tr_idx]
        pre = make_preprocessor(num_cols, use_lp=use_lp)

        if model_type == "ridge":
            pipe = Pipeline([("pre", pre), ("reg", Ridge())])
            grid = {"reg__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]}
            inner = GroupKFold(n_splits=3)
            search = GridSearchCV(pipe, grid, cv=inner.split(X_tr, y_tr, groups=g_tr), scoring="neg_mean_absolute_error", n_jobs=1)
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
        elif model_type == "rf":
            pipe = Pipeline([("pre", pre), ("reg", RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=seed + fold, n_jobs=1))])
            grid = {"reg__max_depth": [4, 8]}
            inner = GroupKFold(n_splits=3)
            search = GridSearchCV(pipe, grid, cv=inner.split(X_tr, y_tr, groups=g_tr), scoring="neg_mean_absolute_error", n_jobs=1)
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
        elif model_type == "gbr":
            pipe = Pipeline([("pre", pre), ("reg", GradientBoostingRegressor(n_estimators=120, subsample=0.8, random_state=seed + fold))])
            grid = {"reg__max_depth": [2, 3], "reg__learning_rate": [0.03, 0.06]}
            inner = GroupKFold(n_splits=3)
            search = GridSearchCV(pipe, grid, cv=inner.split(X_tr, y_tr, groups=g_tr), scoring="neg_mean_absolute_error", n_jobs=1)
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
        else:
            raise ValueError(model_type)

        oof[te_idx] = np.clip(best.predict(X_te), 0.0, 100.0)

        # Held-out permutation importance for Model D
        if len(cols) > 5 and model_type in ["ridge", "gbr"]:
            pi = permutation_importance(best, X_te, y_te, scoring="neg_mean_absolute_error", n_repeats=10, random_state=seed + fold)
            perm_importances.append(pi.importances_mean)

    r_val, _ = stats.pearsonr(y, oof)
    rho_val, _ = stats.spearmanr(y, oof)
    mae_val = float(np.mean(np.abs(y - oof)))
    rmse_val = float(np.sqrt(np.mean((y - oof) ** 2)))
    # Macro within-LP
    lps = df["language_pair"].values
    lp_rs, lp_rhos = [], []
    for lp in np.unique(lps):
        m = lps == lp
        lp_rs.append(stats.pearsonr(y[m], oof[m])[0])
        lp_rhos.append(stats.spearmanr(y[m], oof[m])[0])
    pi_mean = np.mean(perm_importances, axis=0) if perm_importances else None
    return oof, {
        "mae": mae_val, "rmse": rmse_val,
        "pearson_r": float(r_val), "spearman_rho": float(rho_val),
        "macro_pearson_r": float(np.mean(lp_rs)), "macro_spearman_rho": float(np.mean(lp_rhos)),
    }, pi_mean, cols


def main():
    df = pd.read_csv(IN_CSV)
    # Valid DA rows only and rows with valid word probabilities
    df = df[df["has_da"] & df["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    print(f"Analyzing {len(df)} valid-DA validation rows ({df['source'].nunique()} unique sources)")

    y = df["da_mean"].values.astype(float)
    qs = df["raw_pred_score"].values.astype(float)
    resid = y - qs
    abs_err = np.abs(resid)
    groups = df["source"].astype(str).values

    # Controls for partial correlation: Qs + language pair one-hot
    lp_dummies = pd.get_dummies(df["language_pair"], drop_first=True, dtype=float).values
    Z_ctrl = np.column_stack([qs, lp_dummies])

    # 1. Feature correlation analysis
    feat_rows = []
    all_inspect = SENT_FEATURE + LENGTH_FEATURES + TOKEN_FEATURES + ["temp_mean_bad_prob", "temp_pred_bad_ratio_25", "submax_mean_bad_prob", "s43_mean_bad_prob", "s44_mean_bad_prob", "exp2_mean_bad_prob"]
    for f in all_inspect:
        x = df[f].values.astype(float)
        if np.std(x) < 1e-12:
            feat_rows.append({"feature": f, "std": 0.0, "r_da": 0.0, "rho_da": 0.0, "r_resid": 0.0, "r_abs_err": 0.0, "partial_r_da": 0.0, "partial_p_da": 1.0, "partial_r_abs_err": 0.0, "partial_p_abs_err": 1.0})
            continue
        r_da, p_da = stats.pearsonr(x, y)
        rho_da, _ = stats.spearmanr(x, y)
        r_res, p_res = stats.pearsonr(x, resid)
        r_err, p_err = stats.pearsonr(x, abs_err)
        pr_da, pp_da = (partial_corr(x, y, Z_ctrl) if f != "raw_pred_score" else (0.0, 1.0))
        pr_err, pp_err = (partial_corr(x, abs_err, Z_ctrl) if f != "raw_pred_score" else (0.0, 1.0))
        feat_rows.append({
            "feature": f,
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "r_da": float(r_da),
            "p_da": float(p_da),
            "rho_da": float(rho_da),
            "r_resid": float(r_res),
            "p_resid": float(p_res),
            "r_abs_err": float(r_err),
            "p_abs_err": float(p_err),
            "partial_r_da_ctrl_qs_lp": float(pr_da),
            "partial_p_da_ctrl_qs_lp": float(pp_da),
            "partial_r_abserr_ctrl_qs_lp": float(pr_err),
            "partial_p_abserr_ctrl_qs_lp": float(pp_err),
        })

    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(RES_DIR / "feature_analysis.csv", index=False)
    print("\nTop 10 features by |partial_r_da_ctrl_qs_lp|:")
    print(feat_df.reindex(feat_df["partial_r_da_ctrl_qs_lp"].abs().sort_values(ascending=False).index)[
        ["feature", "r_da", "r_resid", "r_abs_err", "partial_r_da_ctrl_qs_lp", "partial_p_da_ctrl_qs_lp"]
    ].head(10).round(4).to_string(index=False))

    # 2. Per-language correlations for key features
    key_feats = ["raw_pred_score", "mean_bad_prob", "max_bad_prob", "std_bad_prob", "top3_mean_bad_prob",
                 "mean_token_entropy", "pred_bad_ratio_50", "pred_bad_ratio_25", "longest_bad_span_25",
                 "mt_word_len", "src_word_len", "src_mt_word_ratio"]
    lp_rows = []
    for lp, grp in df.groupby("language_pair"):
        gy = grp["da_mean"].values
        gqs = grp["raw_pred_score"].values
        gres = gy - gqs
        gerr = np.abs(gres)
        for f in key_feats:
            gx = grp[f].values
            if np.std(gx) < 1e-12:
                r_d = r_r = r_e = pr_d = 0.0
            else:
                r_d = float(stats.pearsonr(gx, gy)[0])
                r_r = float(stats.pearsonr(gx, gres)[0])
                r_e = float(stats.pearsonr(gx, gerr)[0])
                pr_d = float(partial_corr(gx, gy, gqs.reshape(-1, 1))[0]) if f != "raw_pred_score" else 0.0
            lp_rows.append({"language_pair": lp, "n": len(grp), "feature": f, "r_da": r_d, "r_resid": r_r, "r_abs_err": r_e, "partial_r_da_ctrl_qs": pr_d})
    lp_df = pd.DataFrame(lp_rows)
    lp_df.to_csv(RES_DIR / "token_per_language_corrs.csv", index=False)

    # 3. Held-out Model A / B / C / D comparisons
    model_sets = {
        "A_sentence_only": (SENT_FEATURE, False),
        "B_sent_len_lp": (SENT_FEATURE + LENGTH_FEATURES, True),
        "C_sent_token": (SENT_FEATURE + TOKEN_FEATURES, False),
        "D_sent_len_lp_token": (SENT_FEATURE + LENGTH_FEATURES + TOKEN_FEATURES, True),
    }

    comp_rows = []
    oof_store = {}
    perm_rows = []
    for mtype in ["ridge", "rf", "gbr"]:
        print(f"\n--- Evaluating {mtype.upper()} on Models A/B/C/D (5-fold source-grouped CV) ---")
        for mname, (num_cols, use_lp) in model_sets.items():
            oof, metrics, pi_mean, cols_used = eval_feature_set(df, num_cols, use_lp, mtype, groups, y, n_splits=5, seed=42)
            oof_store[(mtype, mname)] = oof
            row = {"model_type": mtype, "feature_set": mname, "n_features": len(cols_used)}
            row.update({k: round(v, 4) for k, v in metrics.items()})
            comp_rows.append(row)
            print(f"  {mname:22s}: MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, r={metrics['pearson_r']:.4f}, rho={metrics['spearman_rho']:.4f}, Macro-r={metrics['macro_pearson_r']:.4f}")
            if mname == "D_sent_len_lp_token" and pi_mean is not None:
                for c, val in zip(cols_used, pi_mean):
                    perm_rows.append({"model_type": mtype, "feature": c, "perm_importance_mae_gain": float(val)})

        # Paired source-grouped bootstrap comparisons (B=2000)
        b_ca = grouped_bootstrap_mae_diff(y, oof_store[(mtype, "A_sentence_only")], oof_store[(mtype, "C_sent_token")], groups, B=2000, seed=42)
        b_db = grouped_bootstrap_mae_diff(y, oof_store[(mtype, "B_sent_len_lp")], oof_store[(mtype, "D_sent_len_lp_token")], groups, B=2000, seed=42)
        print(f"  [Bootstrap C vs A] dMAE={b_ca['obs_dmae']:+.4f} [{b_ca['ci_dmae_lo']:+.4f}, {b_ca['ci_dmae_hi']:+.4f}] (p={b_ca['p_dmae_2s']:.4f}) | dr={b_ca['obs_dr']:+.4f} [{b_ca['ci_dr_lo']:+.4f}, {b_ca['ci_dr_hi']:+.4f}] (p={b_ca['p_dr_2s']:.4f})")
        print(f"  [Bootstrap D vs B] dMAE={b_db['obs_dmae']:+.4f} [{b_db['ci_dmae_lo']:+.4f}, {b_db['ci_dmae_hi']:+.4f}] (p={b_db['p_dmae_2s']:.4f}) | dr={b_db['obs_dr']:+.4f} [{b_db['ci_dr_lo']:+.4f}, {b_db['ci_dr_hi']:+.4f}] (p={b_db['p_dr_2s']:.4f})")
        comp_rows.append({"model_type": mtype, "feature_set": "BOOTSTRAP_C_minus_A", "n_features": 0, "mae": round(b_ca["obs_dmae"], 4), "rmse": np.nan, "pearson_r": round(b_ca["obs_dr"], 4), "spearman_rho": np.nan, "macro_pearson_r": np.nan, "macro_spearman_rho": np.nan, "notes": f"dMAE CI [{b_ca['ci_dmae_lo']:+.4f},{b_ca['ci_dmae_hi']:+.4f}] p={b_ca['p_dmae_2s']:.4f}; dr CI [{b_ca['ci_dr_lo']:+.4f},{b_ca['ci_dr_hi']:+.4f}] p={b_ca['p_dr_2s']:.4f}"})
        comp_rows.append({"model_type": mtype, "feature_set": "BOOTSTRAP_D_minus_B", "n_features": 0, "mae": round(b_db["obs_dmae"], 4), "rmse": np.nan, "pearson_r": round(b_db["obs_dr"], 4), "spearman_rho": np.nan, "macro_pearson_r": np.nan, "macro_spearman_rho": np.nan, "notes": f"dMAE CI [{b_db['ci_dmae_lo']:+.4f},{b_db['ci_dmae_hi']:+.4f}] p={b_db['p_dmae_2s']:.4f}; dr CI [{b_db['ci_dr_lo']:+.4f},{b_db['ci_dr_hi']:+.4f}] p={b_db['p_dr_2s']:.4f}"})

    # Raw baseline row
    base_mae = float(np.mean(abs_err))
    base_rmse = float(np.sqrt(np.mean(resid ** 2)))
    base_r = float(stats.pearsonr(y, qs)[0])
    base_rho = float(stats.spearmanr(y, qs)[0])
    comp_rows.insert(0, {"model_type": "raw_baseline", "feature_set": "Qs_raw", "n_features": 1, "mae": round(base_mae, 4), "rmse": round(base_rmse, 4), "pearson_r": round(base_r, 4), "spearman_rho": round(base_rho, 4), "macro_pearson_r": np.nan, "macro_spearman_rho": np.nan})

    pd.DataFrame(comp_rows).to_csv(RES_DIR / "token_model_comparison.csv", index=False)
    perm_df = pd.DataFrame(perm_rows).sort_values(["model_type", "perm_importance_mae_gain"], ascending=[True, False])
    perm_df.to_csv(RES_DIR / "token_permutation_importance.csv", index=False)
    print("\nTop 8 permutation importance (GBR, Model D):")
    print(perm_df[perm_df["model_type"] == "gbr"].head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
