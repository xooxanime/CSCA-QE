"""Dataset preprocessing and stratified splitting pipeline for IndicQE-APE."""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
SPLITS_DIR = os.path.join("data", "splits")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)

def preprocess_and_save(train_subsample: int = 2400, seed: int = 42):
    """
    Load raw parquet splits, clean invalid records, and prepare
    language-balanced train, val, test, and challenge subsets.
    """
    print("Loading raw benchmark data...")
    train_raw = pd.read_parquet(os.path.join(RAW_DIR, "train.parquet"))
    val_raw = pd.read_parquet(os.path.join(RAW_DIR, "validation.parquet"))
    test_raw = pd.read_parquet(os.path.join(RAW_DIR, "test.parquet"))
    challenge_raw = pd.read_parquet(os.path.join(RAW_DIR, "challenge_test.parquet"))

    # Basic cleaning: drop empty source or mt
    def clean_df(df):
        valid = (df["source"].fillna("").str.strip() != "") & (df["mt"].fillna("").str.strip() != "")
        return df[valid].copy().reset_index(drop=True)

    train_clean = clean_df(train_raw)
    val_clean = clean_df(val_raw)
    test_clean = clean_df(test_raw)
    challenge_clean = clean_df(challenge_raw)

    print(f"Cleaned instances -> Train: {len(train_clean):,}, Val: {len(val_clean):,}, Test: {len(test_clean):,}, Challenge: {len(challenge_clean):,}")

    # Create stratified training set for reproducible CPU training
    # Ensure all language pairs are represented and multi-label instances (with wtag) are prioritized
    if train_subsample is not None and train_subsample < len(train_clean):
        print(f"Creating stratified training set of {train_subsample:,} instances...")
        np.random.seed(seed)
        
        # Stratify by language pair and has_wtag
        strata = []
        for (lp, has_tag), grp in train_clean.groupby(["language_pair", "has_wtag"]):
            strata.append(grp)
        
        # Sample proportionally
        samples_per_stratum = max(50, train_subsample // len(strata))
        sampled_dfs = []
        for s in strata:
            n = min(len(s), samples_per_stratum)
            sampled_dfs.append(s.sample(n=n, random_state=seed))
        
        train_processed = pd.concat(sampled_dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        if len(train_processed) > train_subsample:
            train_processed = train_processed.iloc[:train_subsample]
        print(f"Stratified train set shape: {train_processed.shape}")
        print("Language distribution in stratified train:\n", train_processed["language_pair"].value_counts())
        print("Has wtag distribution in stratified train:\n", train_processed["has_wtag"].value_counts())
    else:
        train_processed = train_clean

    # Save to data/processed/
    train_processed.to_parquet(os.path.join(PROCESSED_DIR, "train.parquet"), index=False)
    val_clean.to_parquet(os.path.join(PROCESSED_DIR, "val.parquet"), index=False)
    test_clean.to_parquet(os.path.join(PROCESSED_DIR, "test.parquet"), index=False)
    challenge_clean.to_parquet(os.path.join(PROCESSED_DIR, "challenge.parquet"), index=False)

    print(f"Saved processed datasets to {PROCESSED_DIR}/")

if __name__ == "__main__":
    preprocess_and_save()
