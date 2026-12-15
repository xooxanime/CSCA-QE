# Equation-to-Source Mapping (`ieee_equations.tex`)

| Equation Label | Description | Source File | Exact Lines |
|---|---|---|---|
| `\eqref{eq:attn_pool}` | v2.2 Lightweight Additive Attention Pooling | `experiments/csca_qe_v22/src/model_v22.py` | Lines 35–45 |
| `\eqref{eq:v1_smoothl1}` | v1 Smooth L1 Regression (raw `[0, 100]`, $\beta=2.0$) | `src/regression_head.py` | Lines 54, 83–84 |
| `\eqref{eq:v1_nll}` | v1 Heteroscedastic NLL (raw `[0, 100]`, $s \in [-4.6, 6.9]$) | `src/regression_head.py` | Lines 45, 72–79 |
| `\eqref{eq:v2_smoothl1}` | v2.1/v2.2 Normalized Smooth L1 (`[0, 1]`, `Exp1`) | `experiments/csca_qe_v22/src/model_v22.py` | Lines 27–30, 159–166 |
| `\eqref{eq:hetero_nll}` | v2/v2.1/v2.2 Normalized Heteroscedastic NLL (`[0, 1]`, $s \in [-5.0, 5.0]$) | `experiments/csca_qe_v2/src/model_v2.py`, `model_v22.py` | `model_v2.py:173-182`; `model_v22.py:159-164` |
| `\eqref{eq:focal_loss}` | Token Focal Loss ($\alpha_1=0.65, \gamma=2.0$, `ignore_index=-100`) | `experiments/csca_qe_v21/src/focal_loss_v21.py` | Lines 11–43 |
| `\eqref{eq:v1_consistency_vars}` | v1 Masked BAD Density & Sentence Degradation (un-detached) | `src/consistency_loss.py` | Lines 33–45, 52–53 |
| `\eqref{eq:v1_consistency}` | v1 Density Agreement ($\text{slack}=0.05, \beta=0.1$) + Concordance ($0.5$) | `src/consistency_loss.py` | Lines 56–77 |
| `\eqref{eq:weighted_bad_density}` | v2+ Stop-Grad Confidence-Weighted Masked BAD Density | `experiments/csca_qe_v21/src/adaptive_consistency_v21.py` | Lines 51–67 |
| `\eqref{eq:v2_cons_aux}` | v2+ Detached Uncertainty Attenuation & Concordance | `experiments/csca_qe_v21/src/adaptive_consistency_v21.py` | Lines 80–96 |
| `\eqref{eq:adaptive_consistency}` | v2+ Gated Adaptive Consistency Loss ($\sigma(\theta_g)$) | `experiments/csca_qe_v21/src/adaptive_consistency_v21.py` | Lines 34–38, 70–77, 98 |
| `\eqref{eq:v1_rank}` | v1 Raw DA Pairwise Margin Ranking ($|y_i-y_j|\ge 5.0$, margin $2.0$) | `src/ranking_loss.py` | Lines 14–65 |
| `\eqref{eq:within_lp_rank}` | v2.1/v2.2 Within-LP Z-Score Ranking ($\Delta z > 0.20$, margin $0.15$) | `experiments/csca_qe_v21/src/language_ranking_v21.py` | Lines 16–69 |
| `\eqref{eq:total_loss}` | Total Multitask Objective | `src/model.py`, `model_v2.py`, `model_v22.py` | `model.py:106-132`; `model_v22.py:205-210` |
