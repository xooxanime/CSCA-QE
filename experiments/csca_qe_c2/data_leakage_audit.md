# Data Leakage Audit: Strict Zero-Shot Separation

## 1. Disjoint Split Verification
We verified across `data/processed/train.parquet`, `data/processed/challenge.parquet`, and `results/predictions/e1_regression_preds.csv` (the matched 2,500-example evaluation slice):

1. **Source Reference Statistics Pool (`train.parquet`)**:
   - **2,400** `en-X` examples (`en-gu`, `en-hi`, `en-ml`, `en-mr`, `en-ta`, `en-te`).
   - Only `(source, mt)` text inputs are used to compute $\boldsymbol{\mu}_{\text{src}} \in \mathbb{R}^{384}$ and $\boldsymbol{\Sigma}_{\text{src}} \in \mathbb{R}^{384 \times 384}$. **No `da_mean` or `wtag` labels are accessed.**
2. **Disjoint Unlabeled Target Adaptation Pool (`challenge.parquet` minus `eval_uids`)**:
   - Contains **10,532** examples total, including:
     - `et-en`: **804** unlabeled examples
     - `ne-en`: **807** unlabeled examples
     - `si-en`: **813** unlabeled examples
     - Seen `en-X` directions: `en-gu` (880), `en-hi` (1,695), `en-ml` (1,162), `en-mr` (1,763), `en-ta` (1,684), `en-te` (924).
   - **UID Overlap with Evaluation Pool**: **0** (verified programmatically).
   - **Label Access**: `da_mean`, `wtag`, `human_ter`, and `mqm_score` are **never loaded or read** during adaptation statistic estimation.
3. **Final Evaluation Pool (`eval_uids`, 2,500 examples; 2,443 valid DA)**:
   - Evaluated **strictly inductively** using frozen `v22_exp1` checkpoints and adaptation matrices pre-computed from the disjoint adaptation pool.
   - `et-en` (196), `ne-en` (193), `si-en` (187), `en-gu` (210), `en-hi` (389; 353 valid DA), `en-ml` (274), `en-mr` (432; 425 valid DA), `en-ta` (423; 409 valid DA), `en-te` (196).
