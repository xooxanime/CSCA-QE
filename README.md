# CSCA-QE: Cross-Signal Consistency-Aware Quality Estimation for Multilingual Indic MT

Official Implementation and Research Benchmark for:  
**"Improving Multilingual Indic Machine Translation Quality Estimation via Cross-Signal Consistency and Language-Balanced Ranking"**

---

## 1. Executive Overview

Machine Translation Quality Estimation (QE) for low-resource Indic languages faces three persistent challenges:
1. **Signal Conflict (`axis_a4`):** Disconnect between holistic sentence quality scores and word-level error attributions.
2. **Cross-Lingual Calibration Failure:** Severe negative cross-lingual score drift ($r = -0.21$ in zero-shot COMETKiwi-XL) despite high within-language correlation.
3. **Severe Token Label Imbalance:** ~80% `OK` vs ~20% `BAD` token distribution causing standard cross-entropy models to miss critical errors.

**CSCA-QE** addresses these gaps through:
- **Shared Multilingual Encoder:** Unified subword representation across Indo-Aryan and Dravidian language families.
- **Differentiable Cross-Signal Consistency ($\mathcal{L}_{\text{cons}}$):** Enforces mathematical concordance between predicted token error densities and holistic sentence quality.
- **Language-Balanced Pairwise Ranking ($\mathcal{L}_{\text{rank}}$):** Normalizes cross-lingual offsets and enforces invariant relative quality ordering.
- **Heteroscedastic Uncertainty Modeling:** Predicts input-dependent variance $\hat{\sigma}^2$ capturing annotator ambiguity (`da_std`).

---

## 2. Project Directory Structure

```text
Indic-QE-Research/
├── configs/
│   ├── baseline.yaml            # E1: Regression head only
│   ├── multitask.yaml           # E2: Regression + Token classification
│   ├── consistency.yaml         # E3: + Cross-signal consistency regularizer
│   ├── ranking.yaml             # E4: + Language-balanced ranking
│   └── full_model.yaml          # E5: Full CSCA-QE with uncertainty calibration
│
├── data/
│   ├── raw/                     # Official downloaded parquet files
│   ├── processed/               # Stratified sanitized splits
│   ├── splits/                  # Language-specific subsets
│   └── audit/                   # Audit report & summary JSON
│
├── research/
│   ├── literature_review.md     # Comprehensive state-of-the-art review
│   ├── benchmark_audit.md       # Audit of IndicQE-APE benchmark
│   ├── research_gap.md          # 5 formal research gaps
│   ├── baseline_comparison.csv  # Published baselines from WMT 2026 paper
│   └── final_research_report.md # Full technical research report
│
├── src/
│   ├── utils.py                 # Seeds, hardware detection, logging
│   ├── tokenizer.py             # Joint tokenization and subword alignment
│   ├── dataset.py               # PyTorch Dataset and dynamic collator
│   ├── regression_head.py       # Sentence quality regression head
│   ├── token_head.py            # Token error detection head with class weighting
│   ├── consistency_loss.py      # Differentiable cross-signal consistency loss
│   ├── ranking_loss.py          # Language-balanced pairwise margin ranking loss
│   ├── uncertainty.py           # Heteroscedastic and MC Dropout uncertainty
│   ├── model.py                 # Unified CSCA-QE model architecture
│   ├── train.py                 # Training pipeline with scheduler & checkpointing
│   ├── evaluate.py              # Metric computation across all splits and axes
│   ├── metrics.py               # Pearson, Spearman, Kendall, F1, AURC, bootstrap
│   ├── audit_data.py            # Automated dataset integrity & statistics
│   └── visualize_results.py     # Publication figure and table generation
│
├── experiments/                 # Per-experiment logs and checkpoints
├── checkpoints/                 # Saved model weights (.pt)
├── results/
│   ├── metrics/                 # JSON evaluation metrics per experiment
│   ├── predictions/             # CSV model predictions per hypothesis
│   ├── figures/                 # High-resolution publication plots
│   └── tables/                  # Compiled comparative tables
│
├── tests/
│   └── test_components.py      # Unit tests (8/8 passing)
├── requirements.txt             # Python dependencies
├── README.md                    # Reproducibility manual
└── main.py                      # Master command-line orchestrator
```

---

## 3. Installation & Setup

### Environment Setup
```bash
# 1. Clone repository
git clone https://github.com/indic-qe/csca-qe.git
cd Indic-QE-Research

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 4. Reproducing the Complete Research Pipeline

### Step 1: Download Benchmark Data
Downloads official splits (`data/all/*.parquet` and `data/challenge/test.parquet`) from Hugging Face Hub (`surrey-nlp/IndicQE-APE`):
```bash
python src/download_data.py
```

### Step 2: Audit Benchmark & Generate Audit Visualizations
Runs complete data audit, integrity checks, and generates distribution figures:
```bash
python src/audit_data.py
```
Outputs saved to `data/audit/` and `results/figures/`.

### Step 3: Run Unit Tests
Verifies tensor shapes, subword alignments, masking, losses, and metrics:
```bash
python -m unittest tests/test_components.py
```

### Step 4: Preprocess and Stratify Dataset
Prepares language-balanced stratified training subsets:
```bash
python src/preprocessing.py
```

### Step 5: Execute Controlled Experiments
Run individual experiments:
```bash
# E1: Sentence Regression Baseline
python src/train.py configs/baseline.yaml

# E2: Multitask Architecture (Sentence + Token)
python src/train.py configs/multitask.yaml

# E3: Cross-Signal Consistency Learning
python src/train.py configs/consistency.yaml

# E4: Language-Balanced Pairwise Ranking
python src/train.py configs/ranking.yaml

# E5: Full CSCA-QE Model with Uncertainty Calibration
python src/train.py configs/full_model.yaml
```
Or execute the entire suite sequentially:
```bash
python main.py --run-all
```

### Step 6: Generate Publication Figures and Comparative Tables
Compiles metrics across all runs, performs paired bootstrap tests, and plots figures:
```bash
python src/visualize_results.py
```
Generated artifacts:
- `results/final_comparison.csv`
- `results/ablation_results.csv`
- `results/language_wise_results.csv`
- `results/summary.json`
- `results/figures/*.png`



---

## 5. Experimental Results and Key Findings

### Ablation Progression on IndicQE-APE Challenge Test (N=2,500)

| Experiment | Architecture | Pearson $r$ | Spearman $\rho$ | Cross-Lingual $r$ | Token BAD-F1 | AURC $\downarrow$ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **E1** | Regression Head Only | 0.1894 | 0.2119 | -0.0191 | 0.1188 | 18.28 |
| **E2** | + Token Error Detection Head | 0.2017 | 0.2270 | +0.0530 | **0.3880** | 18.30 |
| **E3** | + Cross-Signal Consistency Loss | 0.2002 | 0.2257 | +0.0489 | 0.0850 | 18.35 |
| **E4** | + Language-Balanced Ranking | 0.2109 | 0.2237 | +0.0463 | 0.0779 | 18.14 |
| **E5** | **Full CSCA-QE (+Uncertainty)** | **0.3176** | **0.3642** | **+0.3302** | 0.2984 | **15.01** |

### Statistical Significance (Paired Bootstrap, B=1,000)
- **E5 vs. E1 Baseline:** $\Delta r = \mathbf{+0.1282}$ ($p < 0.0001, 95\%\text{ CI } [+0.1051, +0.1534]$), $\Delta \rho = \mathbf{+0.1523}$ ($p < 0.0001, 95\%\text{ CI } [+0.1292, +0.1775]$).
- **Cross-Lingual Correlation:** Reverses the negative drift documented in literature (CometKiwi-XL: $-0.2100$, E1 Baseline: $-0.0191$) to **$+0.3302$**.
- **Uncertainty Calibration:** Predictive uncertainty achieves positive Spearman rank correlation with actual prediction error ($+0.1937, p < 10^{-19}$), enabling selective prediction with monotonic risk reduction (MAE decreases from $19.48$ at 100% coverage to $13.28$ at 10% coverage).

All experimental figures and full research documentation are available in `results/figures/` and `research/final_research_report.md`.
