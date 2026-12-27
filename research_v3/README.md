# research_v3 — CSCA-QE Technical Audit & BA-CSQE Feasibility Study

Non-destructive Phase 1 audit and feasibility workspace. Original repository files were **not** modified.

## Directory Structure
- `audit/`: `project_audit.md`, `code_review.md`, `dataset_audit.md`
- `scripts/`:
  - `verify_baseline.py`: Reproduces `v22_exp1` (s42/43/44) & `v22_exp2` (s42) on `val.parquet`
  - `extract_token_features.py`: Extracts 15 inference-time word-level token & length feature families
  - `analyze_token_usefulness.py`: Univariate/partial correlations & 5-fold source-grouped Model A–D comparison
  - `oracle_analysis.py`: Diagnostic OOF oracle feasibility analysis
  - `benefit_pilot.py`: 3-seed nested source-grouped cross-fitted benefit pilot (`E1–E10`)
  - `evaluate_conflict.py`: Locked Phase 11 A4 conflict benchmark evaluator (`--confirm-final-eval` guard)
  - `generate_figures.py`: Generates all 5 figures in `figures/`
- `predictions/`: `baseline_predictions.parquet`, `baseline_predictions_summary.csv`, `token_features.csv`, `oracle_predictions.csv`, `benefit_predictions.csv`
- `results/`: `baseline_results.csv`, `feature_analysis.csv`, `token_model_comparison.csv`, `token_per_language_corrs.csv`, `token_permutation_importance.csv`, `oracle_results.csv`, `oracle_per_language.csv`, `benefit_pilot_results.csv`, `per_language_results.csv`, `statistical_tests.csv`
- `figures/`: 5 PNG diagnostic plots
- `reports/`: `literature_review.md`, `feasibility_report.md`, `final_recommendation.md`
- `PHASE_1_FINAL_REPORT.md`: Consolidated advisor-ready summary

## Reproducibility Commands
```powershell
C:\Python314\python.exe -u research_v3\scripts\verify_baseline.py
C:\Python314\python.exe research_v3\scripts\extract_token_features.py
C:\Python314\python.exe -u research_v3\scripts\analyze_token_usefulness.py
C:\Python314\python.exe -u research_v3\scripts\oracle_analysis.py
C:\Python314\python.exe -u research_v3\scripts\benefit_pilot.py
C:\Python314\python.exe -u research_v3\scripts\generate_figures.py
```
