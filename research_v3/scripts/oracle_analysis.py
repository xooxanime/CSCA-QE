"""
Phase F: Oracle Feasibility Analysis (DIAGNOSTIC UPPER BOUND ONLY).

Uses strict source-grouped 5-fold CV on val.parquet (3,050 valid DA rows) so that
the token-based correction prediction Qc is ALWAYS generated out-of-fold.

Let:
  Qs       = original sentence prediction (raw, [0, 100])
  Y        = actual human DA score ([0, 100])
  F        = inference-time token features (NO ground truth, NO length/LP leakage in primary token-only correction!)
  Residual = Y - Qs
  Qc       = clip(Qs + predicted_residual, 0, 100)
  OrigErr  = |Y - Qs|
  CorrErr  = |Y - Qc|
  Benefit  = OrigErr - CorrErr   (> 0 means beneficial, < 0 means harmful)
  OracleErr= min(OrigErr, CorrErr)

Evaluates TWO correction variants for transparency:
1. token_only (F = inference-time token features only)
2. full_feat  (F = token + length + language_pair)
And compares Ridge, RandomForest, and GradientBoosting residual predictors.
Also checks replication across seeds s42, s43, s44 (for raw Qs + mean_bad_prob)!

WARNING: Oracle selection uses ground-truth Y and is strictly a diagnostic upper
bound. NEVER report oracle results as deployable model performance.

Outputs:
- research_v3/predictions/oracle_predictions.csv
- research_v3/results/oracle_results.csv
- research_v3/results/oracle_per_language.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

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


def fit_oof_correction(df, num_cols, use_lp, reg_type, y, qs, groups, n_splits=5, seed=42):
    gkf = GroupKFold(n_splits=n_splits)
    resid = y - qs
    cols = num_cols + (["language_pair"] if use_lp else [])
    X = df[cols].copy()
    pred_resid = np.zeros(len(df), dtype=float)

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, resid, groups=groups)):
        transformers = [("num", StandardScaler(), num_cols)]
        if use_lp:
            transformers.append(("lp", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["language_pair"]))
        pre = ColumnTransformer(transformers)

        if reg_type == "ridge":
            reg = Ridge(alpha=100.0)
        elif reg_type == "rf":
            reg = RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=15, random_state=seed + fold, n_jobs=1)
        elif reg_type == "gbr":
            reg = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=seed + fold)
        else:
            raise ValueError(reg_type)

        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(X.iloc[tr_idx], resid[tr_idx])
        pred_resid[te_idx] = pipe.predict(X.iloc[te_idx])

    qc = np.clip(qs + pred_resid, 0.0, 100.0)
    return qc, pred_resid


def summarize_oracle(y, qs, qc, label, feat_set, reg_type):
    orig_err = np.abs(y - qs)
    corr_err = np.abs(y - qc)
    benefit = orig_err - corr_err
    oracle_err = np.minimum(orig_err, corr_err)

    orig_mae = float(np.mean(orig_err))
    corr_mae = float(np.mean(corr_err))
    oracle_mae = float(np.mean(oracle_err))
    stronger_base_mae = min(orig_mae, corr_mae)

    pos = benefit > 1e-9
    neg = benefit < -1e-9
    return {
        "label": label,
        "feature_set": feat_set,
        "corrector": reg_type,
        "n": len(y),
        "orig_mae": round(orig_mae, 4),
        "always_corrected_mae": round(corr_mae, 4),
        "oracle_mae_UPPER_BOUND": round(oracle_mae, 4),
        "max_gain_vs_orig": round(orig_mae - oracle_mae, 4),
        "max_gain_vs_stronger_baseline": round(stronger_base_mae - oracle_mae, 4),
        "always_corr_gain_vs_orig": round(orig_mae - corr_mae, 4),
        "pct_beneficial": round(float(100.0 * np.mean(pos)), 2),
        "pct_harmful": round(float(100.0 * np.mean(neg)), 2),
        "mean_beneficial_mag": round(float(np.mean(benefit[pos])) if pos.any() else 0.0, 4),
        "mean_harmful_mag": round(float(np.mean(-benefit[neg])) if neg.any() else 0.0, 4),
        "benefit_mean": round(float(np.mean(benefit)), 4),
        "benefit_std": round(float(np.std(benefit)), 4),
        "benefit_q10": round(float(np.quantile(benefit, 0.10)), 4),
        "benefit_q50": round(float(np.quantile(benefit, 0.50)), 4),
        "benefit_q90": round(float(np.quantile(benefit, 0.90)), 4),
        "orig_pearson_r": round(float(stats.pearsonr(y, qs)[0]), 4),
        "corr_pearson_r": round(float(stats.pearsonr(y, qc)[0]), 4),
        "oracle_pearson_r_UPPER_BOUND": round(float(stats.pearsonr(y, np.where(benefit > 0, qc, qs))[0]), 4),
    }


def main():
    df = pd.read_csv(IN_CSV)
    df = df[df["has_da"] & df["mean_bad_prob"].notna()].copy().reset_index(drop=True)
    y = df["da_mean"].values.astype(float)
    qs = df["raw_pred_score"].values.astype(float)
    groups = df["source"].astype(str).values

    summary_rows = []
    # Also store primary token-only Ridge (and GBR) + full Ridge corrections for downstream audit/plots
    qc_tok_ridge, pr_tok_ridge = fit_oof_correction(df, TOKEN_FEATURES, False, "ridge", y, qs, groups)
    qc_tok_rf, pr_tok_rf = fit_oof_correction(df, TOKEN_FEATURES, False, "rf", y, qs, groups)
    qc_tok_gbr, pr_tok_gbr = fit_oof_correction(df, TOKEN_FEATURES, False, "gbr", y, qs, groups)
    qc_full_ridge, pr_full_ridge = fit_oof_correction(df, TOKEN_FEATURES + LENGTH_FEATURES, True, "ridge", y, qs, groups)
    qc_full_gbr, pr_full_gbr = fit_oof_correction(df, TOKEN_FEATURES + LENGTH_FEATURES, True, "gbr", y, qs, groups)
    # Control: affine sentence-only recalibration (NO token features!)
    qc_sent_only, pr_sent_only = fit_oof_correction(df, ["raw_pred_score"], False, "ridge", y, qs, groups)
    # Control: sent + length + LP recalibration (NO token features!)
    qc_nontok_full, pr_nontok_full = fit_oof_correction(df, ["raw_pred_score"] + LENGTH_FEATURES, True, "ridge", y, qs, groups)

    for lbl, fs, rt, qc in [
        ("s42_primary", "token_only", "ridge", qc_tok_ridge),
        ("s42_primary", "token_only", "rf", qc_tok_rf),
        ("s42_primary", "token_only", "gbr", qc_tok_gbr),
        ("s42_primary", "token_len_lp", "ridge", qc_full_ridge),
        ("s42_primary", "token_len_lp", "gbr", qc_full_gbr),
        ("s42_control_notok", "sent_only_affine", "ridge", qc_sent_only),
        ("s42_control_notok", "sent_len_lp", "ridge", qc_nontok_full),
    ]:
        summary_rows.append(summarize_oracle(y, qs, qc, lbl, fs, rt))

    # Cross-seed sanity check (s43, s44: minimal mean_bad_prob correction)
    for s_tag, sc_col, tp_col in [("s43_check", "pred_score_s43", "s43_mean_bad_prob"), ("s44_check", "pred_score_s44", "s44_mean_bad_prob")]:
        q_s = df[sc_col].values.astype(float)
        qc_s, _ = fit_oof_correction(df, [tp_col], False, "ridge", y, q_s, groups)
        summary_rows.append(summarize_oracle(y, q_s, qc_s, s_tag, "mean_bad_prob_only", "ridge"))

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(RES_DIR / "oracle_results.csv", index=False)
    print("=== ORACLE FEASIBILITY RESULTS (DIAGNOSTIC UPPER BOUND ONLY) ===")
    print(res_df[["label", "feature_set", "corrector", "orig_mae", "always_corrected_mae", "oracle_mae_UPPER_BOUND", "max_gain_vs_stronger_baseline", "pct_beneficial", "pct_harmful"]].to_string(index=False))

    # Save prediction-level oracle dataframe (using token_only Ridge as primary corrector + full Ridge as secondary)
    orig_err = np.abs(y - qs)
    corr_err_tr = np.abs(y - qc_tok_ridge)
    corr_err_tg = np.abs(y - qc_tok_gbr)
    corr_err_fr = np.abs(y - qc_full_ridge)
    pred_out = pd.DataFrame({
        "uid": df["uid"],
        "source": df["source"],
        "language_pair": df["language_pair"],
        "axis_a4": df["axis_a4"],
        "da_mean": y,
        "Qs_raw": qs,
        "Qc_tok_ridge": qc_tok_ridge,
        "pred_resid_tok_ridge": pr_tok_ridge,
        "Qc_tok_gbr": qc_tok_gbr,
        "Qc_full_ridge": qc_full_ridge,
        "Qc_sent_only": qc_sent_only,
        "Qc_nontok_full": qc_nontok_full,
        "orig_err": orig_err,
        "corr_err_tok_ridge": corr_err_tr,
        "benefit_tok_ridge": orig_err - corr_err_tr,
        "oracle_err_tok_ridge": np.minimum(orig_err, corr_err_tr),
        "corr_err_tok_gbr": corr_err_tg,
        "benefit_tok_gbr": orig_err - corr_err_tg,
        "corr_err_full_ridge": corr_err_fr,
        "benefit_full_ridge": orig_err - corr_err_fr,
    })
    pred_out.to_csv(PRED_DIR / "oracle_predictions.csv", index=False)

    # Per-language oracle breakdown (token_only Ridge)
    lp_rows = []
    for lp, grp in pred_out.groupby("language_pair"):
        s = summarize_oracle(grp["da_mean"].values, grp["Qs_raw"].values, grp["Qc_tok_ridge"].values, lp, "token_only", "ridge")
        lp_rows.append(s)
    lp_df = pd.DataFrame(lp_rows)
    lp_df.to_csv(RES_DIR / "oracle_per_language.csv", index=False)
    print("\n=== PER-LANGUAGE ORACLE (token_only Ridge) ===")
    print(lp_df[["label", "n", "orig_mae", "always_corrected_mae", "oracle_mae_UPPER_BOUND", "max_gain_vs_stronger_baseline", "pct_beneficial", "pct_harmful"]].to_string(index=False))


if __name__ == "__main__":
    main()
