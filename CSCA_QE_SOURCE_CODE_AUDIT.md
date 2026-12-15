# CSCA-QE Source-Code Forensic Audit Report

**Project:** CSCA-QE: Cross-Signal Consistency Aware Multitask Multilingual Indic Machine Translation Quality Estimation  
**Audit Scope:** Complete line-by-line verification of v1 (`src/`), v2 (`experiments/csca_qe_v2/src/`), v2.1 (`experiments/csca_qe_v21/src/`), v2.2 (`experiments/csca_qe_v22/src/`), YAML configs (`configs/`), result JSON/CSVs, and `ieee_paper_materials/main.tex`.  
**Important Repository Note:** No external ChatGPT-generated `main.tex` with a KIET affiliation exists in this workspace; the only `main.tex` present is `ieee_paper_materials/main.tex` (backed up to `ieee_paper_materials/main.tex.bak` before editing).

---

## 1. Files Inspected
- **v1:** `src/model.py` (135 lines), `src/consistency_loss.py` (79 lines), `src/ranking_loss.py` (66 lines), `src/regression_head.py` (89 lines), `src/token_head.py` (70 lines), `src/uncertainty.py` (66 lines), `src/train.py`, `configs/{baseline,consistency,full_model}.yaml`, `results/{final_comparison,ablation_results}.csv`.
- **v2:** `experiments/csca_qe_v2/src/model_v2.py` (237 lines), `adaptive_consistency.py` (114 lines), `improved_ranking.py` (76 lines), `train_v2.py`, `experiments/csca_qe_v2/results/{e6_strong_backbone_metrics,e7_adaptive_consistency_metrics,cometkiwi_matched_eval}.json`.
- **v2.1:** `experiments/csca_qe_v21/src/adaptive_consistency_v21.py` (99 lines), `language_ranking_v21.py` (69 lines), `focal_loss_v21.py` (43 lines), `train_v21.py`, `experiments/csca_qe_v21/results/*_metrics.json`.
- **v2.2:** `experiments/csca_qe_v22/src/model_v22.py` (213 lines), `train_v22.py`, `evaluate_v22.py`, `experiments/csca_qe_v22/v22_{comparison,ablation_comparison,token_analysis,uncertainty_analysis,statistical_analysis,experiment_registry}.csv`.
- **Manuscript:** `ieee_paper_materials/{main.tex,ieee_equations.tex,ieee_tables.tex,ieee_references.bib}`.

---

## 2. Exact Implementation Findings & 3. Consistency Gradient-Flow Analysis

### A. v1 Consistency (`src/consistency_loss.py:17-78`, `src/model.py:121-124`)
- **Sentence degradation:** `norm_quality = (pred_scores / 100.0).clamp(min=0.0, max=1.0)`, `e_hat = 1.0 - norm_quality` (`lines 44-45, 52`). **NOT detached.**
- **Token BAD density:** `bad_probs = F.softmax(token_logits, dim=-1)[:, :, 1]` (`lines 33-34`), `mt_mask = (token_targets >= 0).float()` (`line 37`), `p_bar = (bad_probs * mt_mask).sum(-1) / mt_mask.sum(-1).clamp(min=1.0)` (`lines 41, 53`). **NOT detached.**
- **Pointwise loss:** `F.smooth_l1_loss(F.relu(torch.abs(e_hat - p_bar) - 0.05), 0, beta=0.1)` (`lines 56-58`).
- **Concordance term (`lines 65-75`):** For pairs with `|p_bar[i] - p_bar[k]| > 0.1`, `F.relu(-torch.sign(p_bar_diff[pair_mask]) * score_diff[pair_mask] / 100.0 + 0.05).mean()`. **NOT detached.**
- **Gradient-Flow Verdict:** In v1, **gradients flow into BOTH the sentence regression head AND the token classification head** in both `density_loss` and `concordance_loss`. Any diagnostic claiming `e_hat` was detached in v1 is **FALSE**.

### B. v2 / v2.1 / v2.2 Adaptive Consistency (`adaptive_consistency.py:16-114`, `adaptive_consistency_v21.py:20-99`, `model_v22.py:184-193`)
- **Stop-gradient:** `bad_probs_eff = bad_probs.detach()` when `stop_token_grad=True` (`v2: line 60`, `v2.1/v2.2: line 56`). **Blocks consistency gradients into token head.**
- **Masking & Confidence weighting:** `token_mask = (token_labels != -100) & (attention_mask.bool())` (`model_v2.py:206`, `model_v22.py:185`), `confidence = (bad_probs_eff - 0.5).abs() * 2.0`, `effective_weights = confidence * token_mask.float()` (`lines 61-62`). **Target-token mask MUST appear in the equation.**
- **Severity curve & Uncertainty attenuation:** `mapped_density = torch.sqrt(bad_density.clamp(min=1e-6))` (`line 73`); `unc_weight = torch.exp(-0.5 * var / (var.mean().detach() + 1e-6))` applied as `loss_pointwise * unc_weight.detach()` (`lines 81-83`).
- **Learnable gate:** `self.gate = torch.sigmoid(self.gate_param)` (initialized `-2.0` in v2 `line 22`, `-1.5` in v2.1/v2.2 `line 26`).
- **Concordance gradient subtlety (`lines 89-96`):** `pair_mask = (da_pred_norm.unsqueeze(1) - da_pred_norm.unsqueeze(0)) > 0.05` is a non-differentiable boolean mask, and `violations = F.relu(density_diff + margin)` uses detached `mapped_density`. Thus, when `stop_token_grad=True`, `loss_concordance` sends **zero gradient** to `da_pred_norm` and `token_logits`, updating only `gate_param`!

---

## 4. Regression and Token Loss Verification
- **v1 (`src/regression_head.py:39-88`):** `score = 100 * sigmoid(...)`, `s = clamp(..., -4.6, 6.9)`. `E1–E4` use Smooth L1 ($\beta=2.0$) on `[0,100]`; `E5` uses Heteroscedastic Gaussian NLL on raw `[0,100]` (`lines 75-79`).
- **v2 (`E6`, `E7`, `model_v2.py:173-185`) & v2.1 (`V21-D`) & v2.2 (`Exp2`):** Targets normalized $\tilde{y} = y/100 \in [0,1]$, `s = clamp(log_var, -5.0, 5.0)`, Heteroscedastic NLL `0.5 * exp(-s) * (y_norm - p_norm)^2 + 0.5 * s`.
- **v2.2 `Exp1` (`train_v22.py:33-45`, `model_v22.py:165-166`):** `use_uncertainty=False` $\implies$ **Smooth L1 on `[0,1]` normalized targets** ($\lambda_{\text{reg}}=20.0, \lambda_{\text{tok}}=2.0, \lambda_{\text{cons}}=0.0, \lambda_{\text{rank}}=0.0$).
- **v2.2 `Exp2` (`train_v22.py:46-58`):** `use_uncertainty=True` $\implies$ **Normalized `[0,1]` Heteroscedastic NLL** ($\lambda_{\text{reg}}=25.0, \lambda_{\text{tok}}=2.0, \lambda_{\text{cons}}=0.15, \lambda_{\text{rank}}=0.20$).
- **Token Loss & Calibration:** `OK=0`, `BAD=1`, `ignore_index=-100`. Weighted CE uses `[1.0, 3.5]`. Focal loss (`focal_loss_v21.py:11-43`) uses $\alpha=0.65$ (BAD), $1-\alpha=0.35$ (OK), $\gamma=2.0$. Temperature scaling ($T \in [0.2, 5.0]$) and threshold search ($\tau^* \in [0.25, 0.70]$) occur **strictly during validation evaluation** (`evaluate_v22.py:50-96`), never during training.

---

## 5. Ranking Implementation Verification
- **v1 (`src/ranking_loss.py:14-65`):** Raw DA pairwise margin ranking (`margin=2.0`, `min_score_diff=5.0`), restricted to same-language pairs when `enforce_within_language=True` and same-LP pairs exist in the batch.
- **v2 / v2.1 / v2.2 (`improved_ranking.py:14-76`, `language_ranking_v21.py:16-69`):** **Strictly within-language-pair ranking** (never cross-language!). Standardizes `true_scores_norm` per LP within batch ($z = (y - \mu_g)/\sigma_g$), selects pairs with $\Delta z > 0.25$ (v2) or $0.20$ (v2.1/v2.2), scales margin `0.20 * min(\Delta z, 2.0)` (v2) or `0.15 * min(\Delta z, 2.0)` (v2.1/v2.2), averages violations per LP, then averages across LPs.

---

## 6. Experiment Configuration Discrepancies
1. **`E6`/`E7` Epochs:** `v22_comparison.csv` reports `5` epochs for `E6`; `e6_strong_backbone_metrics.json` and `e7_adaptive_consistency_metrics.json` (closest to executed run) record **`3` epochs** (`XLM-R-Base`, `s=42`).
2. **v1 YAML vs Summary:** `configs/{baseline,consistency,full_model}.yaml` specify `epochs: 2, max_length: 96`; `v22_comparison.csv` lists `5` epochs.
3. **`E6` Backbone:** `FacebookAI/xlm-roberta-base` (`278M`), not `MiniLM-L12` (`118M`).

---

## 7. Audit of `ieee_paper_materials/main.tex` & `ieee_equations.tex`
| Item | Status Before Audit | Correction Applied |
|---|---|---|
| Paper title in `main.tex` | Hyphenated `Consistency-Aware` | Updated to exact title `CSCA-QE: Cross-Signal Consistency Aware Multitask Multilingual Indic Machine Translation Quality Estimation` |
| v1 consistency equation | Missing in `ieee_equations.tex` | Added Eq. 4 (`src/consistency_loss.py`) explicitly noting no stop-gradient on either branch |
| Weighted BAD density equation | Missing `M_t^tok` mask in `ieee_equations.tex` | Added explicit `M_t^tok` in `c_t` (Eq. 5) matching `adaptive_consistency_v21.py:61-62` |
| `unc_weight` detach | Missing `sg[w_unc]` in Eq. 6 | Added `sg[w_unc]` matching `adaptive_consistency_v21.py:83` |
| `v22_exp1` vs `Exp2` in `main.tex` | Needed explicit regression/consistency distinction | Documented Smooth L1 (`Exp1`) vs normalized heteroscedastic NLL + consistency + within-LP ranking (`Exp2`) in `main.tex` |

---

## 8. Corrections Made to `main.tex` & `ieee_equations.tex`
- Backed up `ieee_paper_materials/main.tex` to `ieee_paper_materials/main.tex.bak`.
- Updated `ieee_paper_materials/ieee_equations.tex` (added v1 Eq. 4, `M_t^tok` in Eq. 5, `sg[w_unc]` in Eq. 6, and `g` notation in Eq. 7).
- Updated `ieee_paper_materials/main.tex` title and methodology notes.

## 9. Remaining Unresolved Questions & Compilation Status
- **External `main.tex` with KIET affiliation:** Not present in this workspace (only `ieee_paper_materials/main.tex` exists).
- **LaTeX Compilation:** `pdflatex`, `xelatex`, `lualatex`, and `latexmk` are **not installed** in the environment PATH, so `main.tex` could not be compiled to PDF here.
