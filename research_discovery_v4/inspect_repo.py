import pandas as pd

for p in ["train.parquet", "val.parquet", "test.parquet", "challenge.parquet"]:
    df = pd.read_parquet(f"data/processed/{p}")
    lps = sorted(df["language_pair"].unique().tolist()) if "language_pair" in df.columns else []
    da_col = "da_mean" if "da_mean" in df.columns else ("da" if "da" in df.columns else None)
    da_nan = int(df[da_col].isna().sum()) if da_col else -1
    print(f"{p}: rows={len(df)}, cols={list(df.columns)}, da_col={da_col}, da_nan={da_nan}, lps={lps}")

for csv_p in [
    "results/predictions/e5_uncertainty_preds.csv",
    "experiments/csca_qe_v22/results/v22_exp1_attn_focal_s42_preds.csv",
    "experiments/csca_qe_v22/results/v22_exp2_full_csca_s42_preds.csv",
]:
    d = pd.read_csv(csv_p)
    print(f"{csv_p}: rows={len(d)}, cols={list(d.columns)}")
