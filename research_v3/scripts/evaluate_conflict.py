"""
Phase 11 Benchmark Evaluation Harness (PREPARED ONLY — DO NOT RUN ON FINAL TEST YET).

Evaluates any prediction file (with columns `uid`, `language_pair`, `da_mean`, `da_pred`)
against the official IndicQE-APE English-to-Indic test benchmark (data/processed/test.parquet,
9,730 valid DA examples, 1,139 A4 signal-conflict examples) on ALL required slices:

1. Full English-to-Indic test (9,730 valid DA)
2. A4 conflict subset (1,139 Indic A4 examples)
3. Language- and DA-distribution-matched non-conflict controls (1:1 greedy nearest-neighbor matching)
4. Separate A4 conflict arms:
   - "scored badly, barely edited" (1,095 Indic)
   - "scored well, error-dense" (44 Indic)
5. Per-language performance (en-hi, en-mr, en-ta, en-ml, en-gu, en-te)
6. Results excluding Malayalam (to deconfound the A4 arm imbalance!)
7. Existing matched 2,443 DA-labeled evaluation slice (from e1_regression_preds.csv UIDs)

Safety guard: Refuses to execute unless `--confirm-final-eval` flag is explicitly passed,
preventing accidental test-set peeking during development.

Expected external baseline comparison table (evaluate on identical UIDs before comparing):
- CSCA-QE v2.2 Exp1 (MiniLM-L12)
- CSCA-QE v2 E7 (XLM-R-Base)
- COMETKiwi-DA (wmt22-cometkiwi-da)
- COMETKiwi-XL (wmt23-cometkiwi-da-xl)
- xCOMET-XL (reference-free mode)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def compute_metrics(df_sub: pd.DataFrame, pred_col: str = "da_pred"):
    v = df_sub.dropna(subset=["da_mean", pred_col])
    if len(v) < 3:
        return {"n": len(v), "pearson_r": np.nan, "spearman_rho": np.nan, "mae": np.nan, "rmse": np.nan}
    yt, yp = v["da_mean"].values, v[pred_col].values
    r = float(stats.pearsonr(yt, yp)[0]) if np.std(yt) > 1e-9 and np.std(yp) > 1e-9 else 0.0
    rho = float(stats.spearmanr(yt, yp)[0]) if np.std(yt) > 1e-9 and np.std(yp) > 1e-9 else 0.0
    return {
        "n": int(len(v)),
        "pearson_r": round(r, 4),
        "spearman_rho": round(rho, 4),
        "mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "rmse": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
    }


def match_lp_da_controls(df_test: pd.DataFrame, seed: int = 42):
    """1:1 matching of non-A4 controls to A4 examples within language pair by closest da_mean."""
    rng = np.random.RandomState(seed)
    a4 = df_test[df_test["axis_a4"] & df_test["da_mean"].notna()]
    non_a4 = df_test[(~df_test["axis_a4"]) & df_test["da_mean"].notna()]
    matched_uids = []
    for lp, grp in a4.groupby("language_pair"):
        pool = non_a4[non_a4["language_pair"] == lp].copy()
        pool = pool.sample(frac=1.0, random_state=seed)
        used = set()
        for _, row in grp.iterrows():
            avail = pool[~pool["uid"].isin(used)]
            if len(avail) == 0:
                break
            idx_min = (avail["da_mean"] - row["da_mean"]).abs().idxmin()
            uid_m = avail.loc[idx_min, "uid"]
            matched_uids.append(uid_m)
            used.add(uid_m)
    return df_test[df_test["uid"].isin(set(matched_uids))].copy()


def run_evaluation(preds_path: Path, pred_col: str, output_csv: Path):
    test_df = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    preds_df = pd.read_csv(preds_path) if str(preds_path).endswith(".csv") else pd.read_parquet(preds_path)
    merged = test_df.merge(preds_df[["uid", pred_col]], on="uid", how="inner")

    ref_2500_uids = set(pd.read_csv(ROOT / "results" / "predictions" / "e1_regression_preds.csv")["uid"].tolist())
    merged["axis_a4"] = merged["axis_a4"].fillna(False).astype(bool)
    merged["axis_a4_arm"] = merged["axis_a4_arm"].fillna("").astype(str)

    rows = []
    slices = {
        "full_indic_test": merged[merged["da_mean"].notna()],
        "full_indic_excl_ml": merged[merged["da_mean"].notna() & (merged["language_pair"] != "en-ml")],
        "a4_conflict_all": merged[merged["axis_a4"] & merged["da_mean"].notna()],
        "a4_conflict_excl_ml": merged[merged["axis_a4"] & merged["da_mean"].notna() & (merged["language_pair"] != "en-ml")],
        "a4_arm_badly_barely_edited": merged[(merged["axis_a4_arm"] == "scored badly, barely edited") & merged["da_mean"].notna()],
        "a4_arm_well_error_dense": merged[(merged["axis_a4_arm"] == "scored well, error-dense") & merged["da_mean"].notna()],
        "a4_lp_da_matched_control": match_lp_da_controls(merged),
        "legacy_2443_indic_subset": merged[merged["uid"].isin(ref_2500_uids) & merged["da_mean"].notna()],
    }
    for name, sub in slices.items():
        m = compute_metrics(sub, pred_col)
        m["slice"] = name
        rows.append(m)
    for lp, grp in merged[merged["da_mean"].notna()].groupby("language_pair"):
        m = compute_metrics(grp, pred_col)
        m["slice"] = f"lp_{lp}"
        rows.append(m)

    out_df = pd.DataFrame(rows)[["slice", "n", "pearson_r", "spearman_rho", "mae", "rmse"]]
    out_df.to_csv(output_csv, index=False)
    print(f"Saved conflict evaluation to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="IndicQE-APE A4 Conflict Benchmark Evaluator (Phase 11)")
    parser.add_argument("--preds", type=str, required=True, help="Path to CSV/Parquet with uid and prediction column")
    parser.add_argument("--pred-col", type=str, default="da_pred", help="Prediction column name")
    parser.add_argument("--out", type=str, default="research_v3/results/conflict_benchmark_eval.csv")
    parser.add_argument("--confirm-final-eval", action="store_true", help="Explicit guard against accidental test evaluation during dev")
    args = parser.parse_args()

    if not args.confirm_final_eval:
        raise SystemExit(
            "REFUSED: Test evaluation is locked during Phase 1 feasibility audit. "
            "Pass --confirm-final-eval only during the approved final benchmark phase."
        )
    run_evaluation(Path(args.preds), args.pred_col, Path(args.out))


if __name__ == "__main__":
    main()
