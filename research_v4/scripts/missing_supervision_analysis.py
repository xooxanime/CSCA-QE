"""
Phase 2 - Section 7: Missing Supervision Research Analysis.

Investigates missing token-level (`wtag`) annotation patterns across:
- data/raw/train.parquet (87,253)
- data/processed/train.parquet (2,400)
- data/processed/val.parquet (3,081)
- data/processed/test.parquet (10,032 — schema/coverage audit only, no tuning)

Checks whether missing token labels are:
1. Language-pair dependent
2. Dataset-source (`sources`) dependent
3. Quality-score (`da_mean`) dependent
4. Sentence-length (`source` / `mt` word count) dependent
5. Related to post-edit (`has_pe`) availability

Also designs (without running expensive training) the controlled missingness
experiment (100%, 75%, 50%, 40%, 25%, 10%, 0% random vs language-dependent masking).

Outputs:
  research_v4/results/missing_label_statistics.csv
  research_v4/results/missing_label_by_source.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "research_v4" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def analyze_split(df: pd.DataFrame, split_name: str):
    df = df.copy()
    df["has_wtag_clean"] = df["wtag"].fillna("").astype(str).str.strip() != ""
    df["has_da_clean"] = df["da_mean"].notna()
    df["has_pe_clean"] = df["post_edit"].fillna("").astype(str).str.strip() != ""
    df["src_len"] = df["source"].fillna("").astype(str).str.split().str.len()
    df["mt_len"] = df["mt"].fillna("").astype(str).str.split().str.len()

    rows = []
    for lp, grp in df.groupby("language_pair"):
        wt = grp["has_wtag_clean"]
        da_wt = grp.loc[wt & grp["has_da_clean"], "da_mean"]
        da_nowt = grp.loc[(~wt) & grp["has_da_clean"], "da_mean"]
        # Mann-Whitney / Welch t-test for DA difference between labeled and unlabeled
        if len(da_wt) > 5 and len(da_nowt) > 5:
            _, p_da = stats.ttest_ind(da_wt, da_nowt, equal_var=False)
        else:
            p_da = np.nan
        if wt.sum() > 5 and (~wt).sum() > 5:
            _, p_len = stats.ttest_ind(grp.loc[wt, "mt_len"], grp.loc[~wt, "mt_len"], equal_var=False)
        else:
            p_len = np.nan

        rows.append({
            "split": split_name,
            "language_pair": lp,
            "n": len(grp),
            "n_wtag": int(wt.sum()),
            "wtag_pct": round(100.0 * wt.mean(), 2),
            "n_valid_da": int(grp["has_da_clean"].sum()),
            "n_both_da_wtag": int((wt & grp["has_da_clean"]).sum()),
            "n_pe": int(grp["has_pe_clean"].sum()),
            "pe_pct": round(100.0 * grp["has_pe_clean"].mean(), 2),
            "wtag_given_pe_pct": round(100.0 * wt[grp["has_pe_clean"]].mean(), 2) if grp["has_pe_clean"].any() else 0.0,
            "wtag_given_nope_pct": round(100.0 * wt[~grp["has_pe_clean"]].mean(), 2) if (~grp["has_pe_clean"]).any() else 0.0,
            "da_mean_wtag": round(float(da_wt.mean()), 2) if len(da_wt) else np.nan,
            "da_mean_nowtag": round(float(da_nowt.mean()), 2) if len(da_nowt) else np.nan,
            "da_diff_p": round(float(p_da), 4) if not np.isnan(p_da) else np.nan,
            "mt_len_wtag": round(float(grp.loc[wt, "mt_len"].mean()), 2) if wt.any() else np.nan,
            "mt_len_nowtag": round(float(grp.loc[~wt, "mt_len"].mean()), 2) if (~wt).any() else np.nan,
            "mt_len_diff_p": round(float(p_len), 4) if not np.isnan(p_len) else np.nan,
        })

    # Overall row
    wt = df["has_wtag_clean"]
    da_wt = df.loc[wt & df["has_da_clean"], "da_mean"]
    da_nowt = df.loc[(~wt) & df["has_da_clean"], "da_mean"]
    _, p_da = stats.ttest_ind(da_wt, da_nowt, equal_var=False) if len(da_wt) > 5 and len(da_nowt) > 5 else (0.0, np.nan)
    _, p_len = stats.ttest_ind(df.loc[wt, "mt_len"], df.loc[~wt, "mt_len"], equal_var=False)
    rows.append({
        "split": split_name,
        "language_pair": "ALL",
        "n": len(df),
        "n_wtag": int(wt.sum()),
        "wtag_pct": round(100.0 * wt.mean(), 2),
        "n_valid_da": int(df["has_da_clean"].sum()),
        "n_both_da_wtag": int((wt & df["has_da_clean"]).sum()),
        "n_pe": int(df["has_pe_clean"].sum()),
        "pe_pct": round(100.0 * df["has_pe_clean"].mean(), 2),
        "wtag_given_pe_pct": round(100.0 * wt[df["has_pe_clean"]].mean(), 2) if df["has_pe_clean"].any() else 0.0,
        "wtag_given_nope_pct": round(100.0 * wt[~df["has_pe_clean"]].mean(), 2) if (~df["has_pe_clean"]).any() else 0.0,
        "da_mean_wtag": round(float(da_wt.mean()), 2) if len(da_wt) else np.nan,
        "da_mean_nowtag": round(float(da_nowt.mean()), 2) if len(da_nowt) else np.nan,
        "da_diff_p": round(float(p_da), 4) if not np.isnan(p_da) else np.nan,
        "mt_len_wtag": round(float(df.loc[wt, "mt_len"].mean()), 2),
        "mt_len_nowtag": round(float(df.loc[~wt, "mt_len"].mean()), 2),
        "mt_len_diff_p": round(float(p_len), 4),
    })
    return rows


def analyze_sources(df: pd.DataFrame, split_name: str):
    if "sources" not in df.columns:
        return []
    df = df.copy()
    df["has_wtag_clean"] = df["wtag"].fillna("").astype(str).str.strip() != ""
    df["src_tag"] = df["sources"].fillna("UNKNOWN").astype(str)
    rows = []
    for src, grp in df.groupby("src_tag"):
        rows.append({
            "split": split_name,
            "sources": src,
            "n": len(grp),
            "n_wtag": int(grp["has_wtag_clean"].sum()),
            "wtag_pct": round(100.0 * grp["has_wtag_clean"].mean(), 2),
            "da_valid": int(grp["da_mean"].notna().sum()),
            "da_mean": round(float(grp["da_mean"].mean()), 2) if grp["da_mean"].notna().any() else np.nan,
        })
    return rows


def main():
    all_rows = []
    src_rows = []
    for sname, path in [
        ("raw_train", ROOT / "data/raw/train.parquet"),
        ("proc_train", ROOT / "data/processed/train.parquet"),
        ("val", ROOT / "data/processed/val.parquet"),
        ("test", ROOT / "data/processed/test.parquet"),
    ]:
        df = pd.read_parquet(path)
        all_rows.extend(analyze_split(df, sname))
        src_rows.extend(analyze_sources(df, sname))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(RES_DIR / "missing_label_statistics.csv", index=False)
    pd.DataFrame(src_rows).to_csv(RES_DIR / "missing_label_by_source.csv", index=False)

    print("=== MISSING TOKEN ANNOTATION STATISTICS ===")
    print(res_df[res_df["split"].isin(["raw_train", "proc_train", "val"])][
        ["split", "language_pair", "n", "n_wtag", "wtag_pct", "da_mean_wtag", "da_mean_nowtag", "da_diff_p", "mt_len_wtag", "mt_len_nowtag", "wtag_given_pe_pct"]
    ].to_string(index=False))

    print("\n=== BY DATASET SOURCE (raw_train & val) ===")
    sdf = pd.DataFrame(src_rows)
    print(sdf[sdf["split"].isin(["raw_train", "val"])].sort_values(["split", "n"], ascending=[True, False]).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
