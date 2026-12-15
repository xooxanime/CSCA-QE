# Complete Experimental Results — CSCA-QE (Part 6)

All results below are `[VERIFIED FROM EXPERIMENT OUTPUT]` on the **matched `2,500`-UID (`2,443` valid DA) challenge slice**. Missing values are marked `N/A`.

## 1. Main Sentence-Level & Token-Level Results Across All Versions

| System / Exp ID | Ver | Backbone | Ep | Seeds | Pooled $r$ | Pooled $\rho$ | MAE (Raw) | MAE (Cal) | Macro LP $r$ | Cross-Ling $r$ | BAD-F1 (0.50 / T=0.50) | BAD-F1 (Cal) | Token AUROC | Unc $\rho$ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e1_regression` | v1 | MiniLM-L12 | 5 | 1 | 0.1894 | 0.2119 | 19.96 | N/A | 0.2463 | -0.0191 | 0.1188 | N/A | N/A | 0.0000 |
| `e2_multitask` | v1 | MiniLM-L12 | 5 | 1 | 0.2017 | 0.2270 | 19.97 | N/A | 0.2424 | 0.0530 | 0.3880 | N/A | N/A | 0.0000 |
| `e3_consistency` | v1 | MiniLM-L12 | 5 | 1 | 0.2002 | 0.2257 | 20.03 | N/A | N/A | 0.0489 | 0.0850 | N/A | N/A | N/A |
| `e4_ranking` | v1 | MiniLM-L12 | 5 | 1 | 0.2109 | 0.2237 | 19.82 | N/A | N/A | 0.0463 | 0.0779 | N/A | N/A | N/A |
| `e5_uncertainty` | v1 | MiniLM-L12 | 5 | 1 | **0.3176** | **0.3642** | 19.48 | N/A | 0.2947 | **0.3268** | 0.2984 | N/A | N/A | **0.1937** |
| `e6_strong_backbone` | v2 | XLM-R-Base | 3 | 1 | 0.3370 | 0.3454 | 19.06 | N/A | 0.3789 | 0.1755 | 0.4451 | 0.5246 (@0.40) | N/A | 0.1789 |
| `e7_adaptive_consistency` | v2 | XLM-R-Base | 3 | 1 | **0.3561** | **0.3630** | **18.60** | N/A | N/A | 0.2072 | 0.2954 | 0.4877 (@0.44) | N/A | 0.1861 |
| `v21_a1_weighted_ce` | v2.1 | MiniLM-L12 | 3 | 1 | 0.1494 | N/A | N/A | N/A | 0.2732 | -0.3413 | N/A | 0.5618 (@0.32) | N/A | 0.0000 |
| `v21_a2_focal_loss` (s42) | v2.1 | MiniLM-L12 | 3 | 3* | 0.2426 | 0.2221 | 19.53 | N/A | 0.3122 | -0.0836 | N/A | 0.5369 (@0.44) | **0.5815** | 0.0000 |
| `v21_b_adaptive_cons` | v2.1 | MiniLM-L12 | 3 | 1 | 0.0841 | N/A | N/A | N/A | 0.2525 | -0.4149 | N/A | 0.4237 (@0.48) | N/A | 0.0000 |
| `v21_c_language_rank` | v2.1 | MiniLM-L12 | 3 | 1 | 0.1591 | N/A | N/A | N/A | 0.2841 | -0.3355 | N/A | 0.4901 (@0.46) | N/A | 0.0000 |
| `v21_d_full_csca_v21` | v2.1 | MiniLM-L12 | 3 | 1 | 0.1804 | 0.1856 | 19.75 | N/A | 0.3031 | -0.2112 | N/A | **0.5674** (@0.20) | 0.4752 | 0.0177 |
| `v22_exp1_attn_focal` (3-seed) | v2.2 | MiniLM-L12 | 2 | 3 | 0.2956 ± 0.0221 | 0.2900 ± 0.0112 | 18.75 ± 0.39 | **17.25 ± 0.19** | 0.2766 ± 0.0486 | 0.2630 ± 0.0460 | 0.0775 ± 0.104 | 0.5430 ± 0.0278 | 0.5525 ± 0.0254 | 0.0000 |
| `v22_exp2_full_csca` (s42) | v2.2 | MiniLM-L12 | 2 | 1 | 0.1971 | 0.2048 | 19.29 | 17.72 | 0.2751 | -0.1350 | 0.0003 | 0.5304 (@0.25) | 0.4807 | -0.0494 |
| `COMETKiwi` (External Ref) | Ext | InfoXLM-L (560M) | — | — | 0.6698 | 0.6738 | 15.30 | N/A | 0.6142 | 0.9128 | N/A | N/A | N/A | N/A |

*\*Note: `v21_a2_focal_loss` was also run on seeds 43 (`Macro r=0.2640`) and 44 (`Macro r=0.2526`); `v22_exp1` 3-seed exact values: s42 (`0.2708`), s43 (`0.3029`), s44 (`0.3132`).*

## 2. Paired Bootstrap Statistical Significance (`v22_statistical_analysis.csv`, `B=5,000`, Holm-Bonferroni)
Comparing `v22_exp1_s42` (`r = 0.2708`, $N = 2,443$) against baselines:
- Beats `v22_exp2_full_csca_s42` ($\Delta r = +0.0737$, 95% CI `[0.0410, 0.1062]`, $p = 0.0000$, significant).
- Beats `v1 e1_regression` ($\Delta r = +0.0814$, CI `[0.0470, 0.1161]`, $p = 0.0000$, significant).
- Beats `v21_d_full_csca_v21` ($\Delta r = +0.0904$, CI `[0.0564, 0.1243]`, $p = 0.0000$, significant).
- **Does NOT beat** `v1 e5_uncertainty` ($\Delta r = -0.0468$, CI `[-0.0772, -0.0163]`), `v2 e6_strong_backbone` ($\Delta r = -0.0662$, CI `[-0.0983, -0.0343]`), or `COMETKiwi` ($\Delta r = -0.3990$).
