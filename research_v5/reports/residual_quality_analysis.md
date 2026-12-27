# Phase 3: Natural Human-Score Residual Quality Analysis

**Files:** [residual_quality.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/residual_quality.csv), [residual_per_language.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/residual_per_language.csv), [residual_nuisance_ablation.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/residual_nuisance_ablation.csv).

Using 5-fold source-grouped cross-fitting on `val.parquet` (`N = 1,200` matched across MiniLM + XLM-R E7, and `N = 3,050` full val for MiniLM):
$$Y_{\text{res}} = Y - f_Y(\text{length}, \text{LP}), \quad Q_{\text{res}} = Q - f_Q(\text{length}, \text{LP})$$

| Dataset | Model | Raw `r(Y, Q)` | Nuisance MAE (`f_Y`) | `+ Q_res` MAE | MAE Gain | Residual `r(Y_res, Q_res)` | Residual `p` | Inc. `R²` | Cond. Perm. Imp. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val_1200` | `MiniLM_Exp1_s42` | 0.3202 | 12.4199 | 12.3825 | **+0.0374** | **0.1348** | 2.78e-6 | **0.0157** | 0.1817 |
| `val_1200` | `MiniLM_Exp1_s43` | 0.3658 | 12.4199 | 12.2434 | +0.1765 | 0.1837 | 1.45e-10 | 0.0308 | 0.4464 |
| `val_1200` | `MiniLM_Exp1_s44` | 0.3926 | 12.4199 | 12.1835 | +0.2364 | 0.2028 | 1.33e-12 | 0.0357 | 0.5368 |
| `val_1200` | `XLM-R_E7` | **0.4639** | 12.4199 | **12.1360** | **+0.2839** | **0.2245** | 3.51e-15 | **0.0448** | 0.5649 |
| `val_3050` | `MiniLM_Exp1_s42` | 0.3519 | 12.3114 | 12.1450 | +0.1665 | 0.1688 | 6.20e-21 | 0.0266 | 0.3386 |
| `val_3050` | `MiniLM_Exp1_s43` | 0.3838 | 12.3114 | 12.0485 | +0.2629 | 0.2109 | 5.11e-32 | 0.0431 | 0.5419 |
| `val_3050` | `MiniLM_Exp1_s44` | 0.4295 | 12.3114 | 11.8895 | +0.4219 | 0.2590 | 6.00e-48 | 0.0657 | 0.8150 |

**Interpretation:**
- Both MiniLM and XLM-R E7 contain **statistically significant (`p < 1e-6` to `1e-48`) residual quality signal** beyond length and language pair (`residual_r = 0.135–0.225` on `N=1,200`).
- **However**, the practical effect size is small (`1.6%–4.5%` incremental `R²`, `0.04–0.28` MAE improvement over `f_Y`), showing that the majority of raw correlation (`0.32–0.46`) is inflated by length and language-pair confounding.
- Nuisance ablation on `val_3050`: `lp_only` (`MAE=14.05, r=0.308`), `src_len_only` (`14.12, r=0.227`), `mt_len_only` (`13.99, r=0.265`), `len_ratio_only` (`13.86, r=0.303`), `all_len_only` (`13.00, r=0.420`), `all_len_plus_lp` (`12.31, r=0.528`).
