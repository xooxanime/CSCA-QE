# Phase A — Complete Project Audit

**Project:** CSCA-QE: Cross-Signal Consistency Aware Multitask Multilingual Indic Machine Translation Quality Estimation  
**Workspace:** `c:/Users/asus/OneDrive/Music/nlp_f`  
**Audit Date:** 2026-12-24  
**Total Non-Hidden/Non-Cache Files Audited:** 375 files

---

## 1. Hardware & Software Environment

| Component | Observed Value | Notes |
|---|---|---|
| OS | Windows (PowerShell 5.1) | Workspace on OneDrive-synced folder |
| GPU (physical) | NVIDIA GeForce RTX 3050 (4,096 MiB VRAM, Driver 610.74, CUDA UMD 13.3) | `nvidia-smi` sees GPU, 1,521 MiB used by OS |
| Python | `C:\Python314\python.exe` (Python 3.14.2) | Also present: Python 3.13, Python 3.11 |
| PyTorch | `2.14.1` (**CPU-only**) | `torch.cuda.is_available() == False`, `device_count == 0` |
| Transformers | `5.21.0` | Local HF cache (`~/.cache/huggingface/hub`) was empty |
| Datasets | `5.1.0` | |
| Scikit-learn | `1.9.1` | |
| SciPy | `1.18.1` | |
| Pandas / NumPy / PyArrow | `3.0.5` / `2.5.3` / `26.0.0` | |
| Matplotlib / Seaborn | `3.11.2` / `0.13.2` | |
| SacreBLEU / PyYAML / tqdm | `2.6.0` / `6.0.3` / `4.70.1` | |

> **Key Environment Finding:** Although an RTX 3050 (4 GB) GPU is physically installed, the active Python 3.14 environment runs **CPU-only PyTorch**. This explains why all previous training runs ran on CPU (~20 min/2 epochs for MiniLM-L12; ~115 min/3 epochs for XLM-R-Base).

> **Missing / External Artifacts:**
> - `C:\Users\asus\.cache\huggingface\hub` does **not** contain cached pretrained encoder weights or tokenizer files for `paraphrase-multilingual-MiniLM-L12-v2` or `FacebookAI/xlm-roberta-base` on this machine (likely trained elsewhere or cache cleared). For Phase D reproduction, only the small `config.json` + tokenizer files are needed to instantiate `AutoModel.from_config(cfg)` and load the saved `.pt` weights.
> - `requirements.txt` omits `pyarrow` (required to read `.parquet` datasets), `optuna`, and `unbabel-comet` (used only in `src/test_cometkiwi_evaluator.py` / `experiments/csca_qe_v2/src/eval_cometkiwi_matched.py`).
> - LaTeX compilers (`pdflatex`, `xelatex`, `lualatex`, `latexmk`) are not installed.

---

## 2. Project Architecture & Experiment Mapping

### Top-Level Orchestration & Legacy Files
- `main.py`, `run_all_experiments.py`, `app.py` (Streamlit demo), `README.md`, `requirements.txt`
- Top-level reports: `CSCA_QE_SOURCE_CODE_AUDIT.md`, `csca_qe_v21_final_report.md`, `CSCA_QE_v21_Technical_Report.pdf`
- Tests: `tests/test_components.py`

### Experiment Version Mapping

| Series | Source Code | Configs / Scripts | Saved Checkpoints (`.pt`) | Metrics & Predictions | Status |
|---|---|---|---|---|---|
| **v1 (E1–E5)** | `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `src/tokenizer.py`, `src/dataset.py`, `src/regression_head.py`, `src/token_head.py`, `src/consistency_loss.py`, `src/ranking_loss.py`, `src/uncertainty.py`, `src/preprocessing.py`, `src/download_data.py` | `configs/baseline.yaml` (E1), `configs/multitask.yaml` (E2), `configs/consistency.yaml` (E3), `configs/ranking.yaml` (E4), `configs/full_model.yaml` (E5) | `checkpoints/e1_regression/best_model.pt` (~472 MB)<br>`checkpoints/e2_multitask/best_model.pt`<br>`checkpoints/e3_consistency/best_model.pt`<br>`checkpoints/e4_ranking/best_model.pt`<br>`checkpoints/e5_uncertainty/best_model.pt` | `results/metrics/e{1..5}_*_metrics.json`<br>`results/predictions/e{1..5}_*_preds.csv`<br>`experiments/e{1..5}_*/train_log.json` & `train.log` | **All Available** |
| **v2 (E6–E7, E8)** | `experiments/csca_qe_v2/src/model_v2.py`, `train_v2.py`, `evaluate_v2.py`, `adaptive_consistency.py`, `improved_ranking.py`, `focal_loss.py`, `pcgrad.py`, `eval_cometkiwi_matched.py` | `run_v2_suite.py`, `run_all_and_finalize.py` | `e6_strong_backbone_best.pt` (~1.11 GB, XLM-R-Base)<br>`e7_adaptive_consistency_best.pt` (~1.11 GB)<br>`e8_improved_ranking_best.pt` (~1.11 GB) | `e6_strong_backbone_{metrics.json,preds.csv}`<br>`e7_adaptive_consistency_{metrics.json,preds.csv}`<br>`cometkiwi_matched_{eval.json,preds.csv}` | **E6, E7, COMETKiwi Available**; **E8 metrics/preds MISSING** (checkpoint exists only) |
| **v2.1 Variants** | `experiments/csca_qe_v21/src/model_v21.py`, `train_v21.py`, `evaluate_v21.py`, `adaptive_consistency_v21.py`, `language_ranking_v21.py`, `focal_loss_v21.py`, `significance_v21.py` | `run_v21_suite.py` | `v21_a1_weighted_ce_s42_best.pt`<br>`v21_a2_focal_loss_s{42,43,44}_best.pt`<br>`v21_b_adaptive_consistency_s42_best.pt`<br>`v21_c_language_ranking_s42_best.pt`<br>`v21_d_full_csca_v21_s42_best.pt`<br>`v21_ablation_no_{cons,rank,unc}_s42_best.pt` | `experiments/csca_qe_v21/results/*_{metrics.json,preds.csv}`, `experiment_registry.csv`, `v21_comparison.csv` | **All Available** |
| **v2.2 Exp1** | `experiments/csca_qe_v22/src/model_v22.py`, `train_v22.py`, `evaluate_v22.py`, `analyze_and_plot_v22.py` | `run_multiseed_v22.py` | `v22_exp1_attn_focal_s42_best.pt` (~471 MB)<br>`v22_exp1_attn_focal_s43_best.pt`<br>`v22_exp1_attn_focal_s44_best.pt` | `v22_exp1_attn_focal_s{42,43,44}_{metrics.json,preds.csv}`, `v22_experiment_registry.csv`, `v22_comparison.csv` | **All Available** (Primary baseline) |
| **v2.2 Exp2** | Same as v2.2 Exp1 (`V22_CONFIGS["v22_exp2_full_csca"]`) | `train_v22.py` | `v22_exp2_full_csca_s42_best.pt` (~471 MB) | `v22_exp2_full_csca_s42_{metrics.json,preds.csv}` | **Seed 42 Available** (no s43/s44) |
| **Other Prior Explorations** | `experiments/csca_qe_c2/`, `experiments/bicas_qe/`, `research/`, `research_architecture/`, `research_discovery/`, `research_discovery_v4/` | Prior analysis scripts, representations (`reps_s{42,43,44}.npz`), paper drafts (`ieee_paper_materials/`) | None (representation-only / frozen analyses) | Prior CSVs and markdown reports | Present in repo; treated as context, not blindly trusted |

---

## 3. Data Directory Inventory

| Path | Rows | Columns | Purpose |
|---|---:|---:|---|
| `data/raw/train.parquet` | 87,253 | 48 | Official IndicQE-APE `data/all/train.parquet` (34.1 MB) |
| `data/raw/validation.parquet` | 3,081 | 48 | Official IndicQE-APE `data/all/validation.parquet` (1.57 MB) |
| `data/raw/test.parquet` | 10,032 | 48 | Official IndicQE-APE `data/all/test.parquet` (5.52 MB) |
| `data/raw/challenge_test.parquet` | 13,032 | 48 | Official IndicQE-APE `data/challenge/test.parquet` (6.57 MB; = Indic 10,032 + OOD X-en 3,000) |
| `data/processed/train.parquet` | 2,400 | 48 | Stratified subsample created by `src/preprocessing.py` (1.63 MB) |
| `data/processed/val.parquet` | 3,081 | 48 | Copy of raw val (non-empty `source` & `mt`) |
| `data/processed/test.parquet` | 10,032 | 48 | Copy of raw test |
| `data/processed/challenge.parquet` | 13,032 | 48 | Copy of raw challenge_test |

---

## 4. Training Pipeline Summary (v1 vs v2 vs v2.1 vs v2.2)

| Setting | v1 (E1–E5) | v2 (E6–E7) | v2.1 (A1–D) | v2.2 (Exp1 / Exp2) |
|---|---|---|---|---|
| Backbone | MiniLM-L12 (118M) | XLM-R-Base (278M) | MiniLM-L12 (118M) | MiniLM-L12 (118M) |
| Pooling | `[CLS]` (`sequence_output[:,0,:]`) | Mean pooling | Mean pooling | Attention pooling (`LightweightAttentionPooling`) |
| Actual Epochs | **2** (`configs/*.yaml`, `train_log.json`) | **3** (`e6/e7_metrics.json`) | **3** | **2** |
| Max Length | 96 | 128 | 128 | 128 |
| Batch Size | 16 | — | 16 (32 in some runs) | 32 |
| Learning Rate | `3e-5` (uniform) | — | `5e-5` enc / `1.5e-4` heads | `5e-5` enc / `1.5e-4` heads |
| Sampling | `shuffle=True` | — | `shuffle=True` | `WeightedRandomSampler` (inverse LP count) |
| Val Selection Split | 800-row sample (`seed=42`) | — | 1,000-row sample (`seed`) | 1,000-row sample (`random_state=seed`) |
| Regression Target Scale | Raw `[0, 100]` | Normalized `[0, 1]` | Normalized `[0, 1]` | Normalized `[0, 1]` |
| Token Loss | Weighted CE `[1.0, 3.5]` | Focal (`alpha=0.65, gamma=2.0`) | Weighted CE or Focal | Focal (`alpha=0.65, gamma=2.0`) |
| Calibration | None | Threshold only | Val threshold `[0.20, 0.74]` | Val affine + temp `[0.2, 5.0]` + th `[0.25, 0.70]` |
| Eval Slice | `challenge.parquet.sample(2500, seed=42)` (2,443 valid DA) | Matched 2,500 UIDs | Matched 2,500 UIDs | Matched 2,500 UIDs |

---

## 5. Key Hyperparameters & Loss Weights (v2.2)

- **Exp1 (`v22_exp1_attn_focal`):** `regression_weight=20.0` (Smooth L1 on `[0,1]`), `token_weight=2.0` (Focal `α=0.65, γ=2.0`), `consistency_weight=0.0`, `ranking_weight=0.0`, `use_uncertainty=False`, `balanced_sampling=True`.
- **Exp2 (`v22_exp2_full_csca`):** `regression_weight=25.0` (Heteroscedastic NLL on `[0,1]`, `log_var ∈ [-5, 5]`), `token_weight=2.0` (Focal), `consistency_weight=0.15` (`stop_token_grad=True`, `sqrt(bad_density)`, confidence weighting, learnable sigmoid gate init `-1.5`), `ranking_weight=0.20` (within-LP z-score margin ranking `base_margin=0.15, min_score_gap=0.20`), `balanced_sampling=True`.
- **Seeds:** Exp1 has `{42, 43, 44}`; Exp2 has `{42}` only.

---

## 6. Saved Prediction Files Inventory

- `results/predictions/e{1..5}_*_preds.csv`: 2,500 rows (matched challenge slice; **sentence-level only, no token probabilities saved**)
- `experiments/csca_qe_v2/results/{e6,e7,cometkiwi_matched}_*_preds.csv`: 2,500 rows (**no token probabilities saved**)
- `experiments/csca_qe_v21/results/*_preds.csv`: 2,500 rows (**no token probabilities saved**)
- `experiments/csca_qe_v22/results/v22_exp{1,2}_*_preds.csv`: 2,500 rows (**no token probabilities saved**)

> **Implication:** Because none of the saved CSVs store token-level probabilities, reproducing `v22_exp1` from its checkpoint (`v22_exp1_attn_focal_s42_best.pt`) is strictly required for Phase E–G.
