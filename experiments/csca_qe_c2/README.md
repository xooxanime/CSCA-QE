# CSCA-QE C2: Zero-Shot Unsupervised Representation Adaptation Investigation

This directory (`experiments/csca_qe_c2/`) contains the complete **Devil Mode** empirical and theoretical investigation of **Candidate C2** (*Unsupervised Subspace Mean-Centering and Outlier-Dimension Whitening for Zero-Shot `X-en` Quality Estimation*) using frozen `v22_exp1_attn_focal` checkpoints (`Seeds 42, 43, 44`; **0 training epochs**).

## Key Conclusion
**C2 is FALSIFIED (`No meaningful improvement`)**: Every unsupervised feature-alignment method (`E1`–`E6`, `CORAL`, `ZCA`, `PCA`) **degraded** 3-seed Pooled Pearson (`0.2956` baseline $\to$ `0.2393` Full C2, `0.2435` CORAL) and Pooled MAE (`18.75` $\to$ `19.58`), because aligning unseen `ne-en`/`si-en` embeddings (`DA = 36.4 / 51.1`) to `train.parquet` (`DA = 76.1`) forces the regression head to treat low-quality OOD translations as high-quality `en-X` training examples.

## Directory Structure
- `pipeline_audit.md` — Exact `v22_exp1` architecture, attention-pooling representation, and MLP head audit
- `data_leakage_audit.md` — Verification of 0 UID overlap between adaptation pool and evaluation pool
- `novelty_collision_audit.md` — Collision check against CORAL, BERT-Whitening, Chang et al., and Hämmerl et al.
- `adaptation_methodology.md` — Exact mathematical formulations, invertibility, and head compatibility
- `statistical_analysis.md` — 3-seed Mean ± Std and $B=2,000$ paired stratified bootstrap CIs
- `failure_analysis.md` — 10-point Devil Mode failure investigation
- `final_c2_report.md` — Complete executive report and final scientific verdict
- `experiment_registry.csv`, `comparison_results.csv`, `language_pair_results.csv`, `representation_analysis.csv`
- `figures/` — All 7 diagnostic plots
- `src/extract_and_run_c2.py`, `src/generate_c2_plots.py`
