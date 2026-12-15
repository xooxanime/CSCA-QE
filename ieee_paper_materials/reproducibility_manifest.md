# Reproducibility Manifest — CSCA-QE (Part 11)

- **Python & Frameworks:** Python 3.14, PyTorch, HuggingFace `transformers` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` supported once cached), `scikit-learn`, `scipy`, `pandas`, `numpy`.
- **Pretrained Backbones:**
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`118M`, `d=384`) — `v1`, `v2.1`, `v2.2`.
  - `FacebookAI/xlm-roberta-base` (`278M`, `d=768`) — `v2 (E6, E7)`.
  - `Unbabel/wmt22-cometkiwi-da` (`560M` InfoXLM-Large) — external evaluation baseline only.
- **Data Artifacts:** `data/processed/{train,val,test,challenge}.parquet`; matched challenge reference UIDs in `results/predictions/e1_regression_preds.csv` (`2,500` UIDs, `2,443` valid `da_mean`).
- **Seeds & Checkpoints:**
  - `v1`: `checkpoints/{e1_regression,e2_multitask,e3_consistency,e4_ranking,e5_uncertainty}/` (seed `42`, 5 epochs, `lr=3e-5`, `bs=16`).
  - `v2`: `experiments/csca_qe_v2/checkpoints/{e6_strong_backbone,e7_adaptive_consistency}/` (seed `42`, 3 epochs).
  - `v2.1`: `experiments/csca_qe_v21/checkpoints/` (seed `42`, plus `v21_a2` seeds `43, 44`, 3 epochs).
  - `v2.2`: `experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s{42,43,44}_best.pt` and `v22_exp2_full_csca_s42_best.pt` (2 epochs, `bs=32`, `lr=5e-5`).
- **Key Scripts:** `src/train.py`, `src/evaluate.py`, `experiments/csca_qe_v2/src/train_v2.py`, `experiments/csca_qe_v21/src/train_v21.py`, `experiments/csca_qe_v22/src/train_v22.py`, `experiments/csca_qe_v22/src/evaluate_v22.py`.
