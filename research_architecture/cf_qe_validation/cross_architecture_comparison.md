# Cross-Architecture Comparison — Source-Ablation Validation

**Models Evaluated (Zero Retraining, Exact Original Checkpoints):**
- **A. MiniLM-L12 (`v22_exp1`)**: 118M params, 3 seeds (`s42`, `s43`, `s44`), trained on 2.4k IndicQE-APE (`en-X`), evaluated on `Probe300` ($N=300$) and `Full2443` ($N=2,443$).
- **B. E6 XLM-R-Base**: 278M params, trained on 2.4k IndicQE-APE (`en-X`), evaluated on `Probe300` ($N=300$) and `Full2443` ($N=2,443$).
- **C. COMETKiwi (`Unbabel/wmt22-cometkiwi-da`, InfoXLM-Large)**: 560M params, external pretrained baseline, evaluated on `Probe300` ($N=300$).

---

## 1. Headline Comparison (`Probe300`, $N = 300$, Identical Examples)

| Model | Condition | Pred Mean ± Std | Pooled $r$ | $\Delta r$ (95% CI) | Spearman $\rho$ | MAE | Cal Slope | Seen $r$ (`en-X`) | Unseen $r$ (`X-en`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **MiniLM-L12 (3-seed mean)** | `Original` | 75.18 ± 9.09 | **0.3143** | — | 0.3215 | **19.39** | 0.7876 | **0.4190** | 0.1615 |
| | `Target_Only` | 82.09 ± 7.14 | **0.3751** | +0.0608 (s42: +0.1211) | 0.3657 | 23.13 | 1.2233 | 0.2137 | 0.2008 |
| | `Shuffled_Source` | 74.90 ± 9.37 | 0.2648 | -0.0496 | 0.2721 | 20.41 | 0.6537 | 0.1168 | **0.2881** |
| | `Source_Masked` | 80.51 ± 8.07 | 0.3966 | +0.0822 | 0.3683 | 22.07 | 1.1337 | 0.2354 | **0.3006** |
| | `Source_Length_Ctrl` | 82.11 ± 6.08 | 0.3958 | +0.0814 | 0.3955 | 23.02 | 1.6427 | 0.3283 | **0.3320** |
| **E6 XLM-R-Base** | `Original` | 77.52 ± 7.62 | **0.3137** | — | 0.3483 | 20.11 | 0.9333 | **0.4454** | 0.1781 |
| | `Target_Only` | 80.13 ± 7.11 | **0.5327** | **+0.2190** [0.113, 0.329] | 0.4987 | 20.83 | 1.6988 | 0.3606 | **0.3618** |
| | `Shuffled_Source` | 74.92 ± 9.04 | 0.3636 | +0.0499 [-0.058, 0.158] | 0.3685 | 19.42 | 0.9122 | 0.1925 | 0.2769 |
| | `Source_Masked` | 78.91 ± 5.63 | 0.4699 | +0.1561 [0.036, 0.278] | 0.4931 | 20.44 | 1.8943 | 0.3960 | 0.3406 |
| | `Source_Length_Ctrl` | 72.05 ± 7.31 | **0.5748** | **+0.2611** [0.179, 0.347] | 0.5724 | **16.90** | 1.7845 | **0.5030** | 0.2857 |
| **COMETKiwi (InfoXLM-L)** | `Original` | 55.79 ± 10.68 | **0.6785** | — | **0.6820** | **15.40** | 1.4412 | **0.5953** | **0.8060** |
| | `Target_Only` | 34.26 ± 9.80 | 0.3549 | **-0.3236** [-0.411, -0.235] | 0.3537 | 30.76 | 0.8216 | 0.2505 | 0.4011 |
| | `Shuffled_Source` | 27.13 ± 4.44 | 0.1887 | **-0.4898** [-0.602, -0.383] | 0.1477 | 37.09 | 0.9650 | 0.1166 | 0.2206 |
| | `Source_Masked` | 28.41 ± 5.44 | 0.2167 | **-0.4618** [-0.567, -0.362] | 0.2248 | 36.31 | 0.9045 | 0.2441 | 0.3140 |
| | `Source_Length_Ctrl` | 33.72 ± 5.56 | 0.3703 | **-0.3082** [-0.395, -0.223] | 0.3726 | 31.41 | 1.5101 | 0.2868 | 0.2842 |

---

## 2. Full Valid Set (`Full2443`, $N = 2,443$) — Pooled $r$ vs. Within-LP Macro Avg $r$

| Model | Condition | Pooled $r$ | Within-LP Macro Avg $r$ | Seen $r$ (`en-X`) | Unseen $r$ (`X-en`) | MAE |
|---|---|---:|---:|---:|---:|---:|
| **MiniLM_v22_s42** | `Original` | 0.2708 | **0.2240** | **0.3538** | **0.1319** | **18.48** |
| | `Target_Only` | **0.3698** | 0.1028 | 0.1491 | 0.0907 | 21.06 |
| | `Shuffled_Source` | 0.2416 | 0.0657 | 0.0879 | 0.0998 | 19.55 |
| | `Source_Masked` | **0.4344** | 0.1446 | 0.1512 | 0.1068 | 21.90 |
| | `Source_Length_Ctrl` | **0.4123** | 0.1375 | 0.2464 | 0.0932 | 19.04 |
| **MiniLM_v22_s43** | `Original` | **0.3029** | — | **0.4035** | 0.0727 | **19.19** |
| | `Target_Only` | 0.2654 | — | 0.2746 | 0.0085 | 21.08 |
| | `Shuffled_Source` | 0.2661 | — | 0.2293 | 0.1158 | 19.51 |
| | `Source_Masked` | 0.1830 | — | 0.3569 | **0.2841** | 20.58 |
| | `Source_Length_Ctrl` | 0.1486 | — | 0.3030 | **0.2789** | 22.70 |
| **MiniLM_v22_s44** | `Original` | 0.3132 | — | **0.4380** | 0.0611 | **18.57** |
| | `Target_Only` | **0.3955** | — | 0.2402 | 0.0927 | 22.75 |
| | `Shuffled_Source` | 0.2848 | — | 0.1559 | 0.0788 | 19.54 |
| | `Source_Masked` | **0.4894** | — | 0.2908 | **0.1754** | 19.67 |
| | `Source_Length_Ctrl` | **0.4519** | — | 0.3050 | **0.2400** | 23.45 |
| **E6 XLM-R-Base** | `Original` | 0.3327 | **0.3728** | **0.4780** | 0.1322 | 19.08 |
| | `Target_Only` | **0.4922** | 0.2141 | 0.3485 | **0.2321** | 19.49 |
| | `Shuffled_Source` | 0.3745 | 0.1392 | 0.2664 | 0.0698 | 18.53 |
| | `Source_Masked` | 0.3704 | 0.1844 | 0.2745 | **0.2236** | 19.35 |
| | `Source_Length_Ctrl` | **0.5391** | 0.3009 | 0.4495 | **0.2295** | **16.26** |

---

## 3. Core Cross-Architecture Conclusions

1. **The "Target-Only Beats Original" Phenomenon Completely Vanishes on COMETKiwi:**
   - COMETKiwi (`InfoXLM-Large`) achieves `r = 0.6785` on `Original` (`Seen = 0.5953`, `Unseen = 0.8060`, `MAE = 15.40`) and collapses to `r = 0.3549` (`-0.3236`, `p = 1.0` for `r_cond > r_orig`, `MAE = 30.76`) on `Target_Only`, `0.2167` on `Source_Masked`, and `0.1887` on `Shuffled_Source`.
   - Therefore, **target-fluency dominance is NOT an inherent architectural flaw of source-conditioned cross-encoder QE**.
2. **Both 2.4k-Finetuned Encoders (`MiniLM-L12` and `E6 XLM-R-Base`) Exhibit the Pooled-r Inversion — Because of Cross-Pair Calibration Drift, Not Better Adequacy:**
   - Notice that **E6 XLM-R-Base** actually shows an *even larger* pooled `Target_Only` jump than MiniLM (`0.3327 -> 0.4922` on `Full2443`, $\Delta r = +0.1595$, 95% CI `[0.1189, 0.1961]`).
   - **However**, in *both* `MiniLM_v22_s42` and `E6_XLMR_Base`, **within-LP macro-average Pearson drops sharply** when removing the source:
     - `MiniLM_v22_s42`: `0.2240` (`Original`) $\to$ `0.1028` (`Target_Only`) $\to$ `0.0657` (`Shuffled_Source`).
     - `E6_XLMR_Base`: `0.3728` (`Original`) $\to$ `0.2141` (`Target_Only`) $\to$ `0.1392` (`Shuffled_Source`).
   - **And `Seen_r` (`en-X`) drops in every single MiniLM seed and in E6** (`MiniLM s42: 0.3538 -> 0.1491`, `s43: 0.4035 -> 0.2746`, `s44: 0.4380 -> 0.2402`, `E6: 0.4780 -> 0.3485`).
3. **Seed Variance in MiniLM (`s43` vs `s42/s44`):**
   - Even within MiniLM-L12, `s43` does **not** show `Target_Only > Original` on pooled $r$ (`0.3029 -> 0.2654` on `Full2443`), proving that the direction of the pooled artifact depends on how each seed's head calibrates `en-X` vs `X-en` mean offsets when the source is removed.

Visual comparisons are saved in:
- [cross_architecture_probe300.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_architecture/cf_qe_validation/figures/cross_architecture_probe300.png)
- [pooled_vs_within_lp_confound.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_architecture/cf_qe_validation/figures/pooled_vs_within_lp_confound.png)
- [per_lp_source_ablation.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_architecture/cf_qe_validation/figures/per_lp_source_ablation.png)
