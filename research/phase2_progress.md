# Phase 2 Progress Report: Dataset Audit and Preprocessing

## Completed Tasks
1. Downloaded the official IndicQE-APE benchmark splits directly from Hugging Face (`surrey-nlp/IndicQE-APE`) into `data/raw/`:
   - `data/raw/train.parquet` (87,253 rows)
   - `data/raw/validation.parquet` (3,081 rows)
   - `data/raw/test.parquet` (10,032 rows)
   - `data/raw/challenge_test.parquet` (13,032 rows)
2. Implemented `src/audit_data.py` and executed full benchmark data audit:
   - Verified data completeness and schema integrity (48 columns).
   - Confirmed empty segment counts: 0 empty source segments, 0 empty MT segments.
   - Confirmed quality score range is strictly bounded $[0.0, 100.0]$.
   - Audited token-level error annotations: identified severe class imbalance (~80.4% OK vs 19.6% BAD in train; 25.9% BAD in validation; 38.3% BAD in test).
   - Verified zero cross-split leakage: exactly 0 source segment overlap between Train-Validation, Train-Test, and Train-Challenge splits.
3. Generated all required publication-quality audit visualization plots in `results/figures/`:
   - `language_pair_distribution.png`
   - `quality_score_distribution.png`
   - `token_label_imbalance.png`
   - `sentence_length_distribution.png`
   - `missing_data_statistics.png`
   - `difficulty_axes_distribution.png`
4. Generated structured JSON audit summary (`data/audit/audit_summary.json`) and comprehensive audit report (`data/audit/data_audit_report.md`).

## Pending Tasks (Moving to Phase 3)
1. Implement preprocessing pipeline and PyTorch dataset/dataloader (`src/preprocessing.py`, `src/tokenizer.py`, `src/dataset.py`).
2. Establish baseline models:
   - E0: Benchmark published baseline (COMET/COMETKiwi & LLMs) reference numbers.
   - E1: Multilingual encoder + sentence-level regression head.
   - E2: Multilingual encoder + multitask regression & token-level classification heads.

