# Phase 1 Progress Report: Literature and Benchmark Investigation

## Completed Tasks
1. Located official paper (*IndicQE-APE: A Benchmark for Quality Estimation and Automatic Post-Editing for Indic Languages*, arXiv:2608.16344, WMT 2026).
2. Located and inspected official Hugging Face dataset repository (`surrey-nlp/IndicQE-APE`) and code repository (`https://github.com/surrey-nlp/IndicQE-APE`).
3. Verified dataset scale (126,754 instances, 9 language pairs: en-hi, en-mr, en-ta, en-gu, en-te, en-ml, et-en, ne-en, si-en).
4. Inspected all 48 schema fields, including `da_mean`, `da_z_mean`, `wtag`, `mt_tokens`, `post_edit`, `human_ter`, `mqm_spans`, and difficulty axes (`axis_a1` to `axis_a4`).
5. Identified published baseline metrics for zero-shot LLMs and COMET models (`CometKiwi-DA`, `CometKiwi-XL`, `XCOMET-XL`, `GPT-5.5`, etc.).
6. Verified licensing terms (CC BY 4.0 for Indic/Malayalam/derived data; CC0 1.0 for MLQE-PE).
7. Produced all Phase 1 documentation:
   - `research/literature_review.md`
   - `research/benchmark_audit.md`
   - `research/baseline_comparison.csv`
   - `research/research_gap.md`

## Pending Tasks (Moving to Phase 2)
1. Download official splits (`data/all/train.parquet`, `data/all/validation.parquet`, `data/all/test.parquet`, and challenge test set).
2. Perform comprehensive data audit (missing values, class imbalance in OK/BAD tags, score distribution, token alignment, sequence length distributions, difficulty axis proportions).
3. Preprocess and create clean audit reports and visualization artifacts in `data/audit/` and `results/figures/`.

