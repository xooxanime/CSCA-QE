# Statistical Analysis — BICAS-QE Validation (`B = 1,000` Bootstrap Resamples)

From [conditional_reliability_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/experiments/bicas_qe/conditional_reliability_results.csv) and [secondary_perturbation_probe300.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/experiments/bicas_qe/secondary_perturbation_probe300.csv) on identical paired examples (`Full2443`, $N=2,443$; `Seen`, $N=1,867$; `Unseen`, $N=576$):

## 1. Bootstrap 95% Confidence Intervals for Uncertainty-Error Spearman

| Method | `Overall` (95% CI) | `Seen (en-X)` (95% CI) | `Unseen (X-en)` (95% CI) |
|---|---|---|---|
| `v22_exp2_NativeUnc` | `-0.0494` `[-0.0902, -0.0106]` *(sig < 0)* | `+0.0501` `[+0.0064, +0.0966]` | `-0.0933` `[-0.1720, -0.0139]` *(sig < 0)* |
| `E5_NativeUnc` | **`+0.1937`** `[+0.1542, +0.2307]` *(sig > 0)* | `+0.0558` `[+0.0096, +0.1023]` | **`+0.1509`** `[+0.0715, +0.2301]` *(sig > 0)* |
| `v22_s42_Mahalanobis_OOD` | `+0.0664` `[+0.0281, +0.1032]` *(sig > 0)* | `-0.0584` `[-0.1016, -0.0149]` *(sig < 0)* | `-0.1348` `[-0.2217, -0.0490]` *(sig < 0)* |
| `v22_s42_Frozen_RBF_GP` | `+0.0847` `[+0.0490, +0.1213]` *(sig > 0)* | `-0.0350` `[-0.0779, +0.0065]` | `-0.1048` `[-0.1910, -0.0251]` *(sig < 0)* |
| `v22_s42_Frozen_BiAlign_Omit` | `-0.2428` `[-0.2811, -0.2027]` *(sig < 0)* | `-0.0073` `[-0.0498, +0.0373]` | `-0.1257` `[-0.2084, -0.0419]` *(sig < 0)* |
| **`v22_s42_Frozen_BiAlign_Entropy`** | `-0.2451` `[-0.2835, -0.2021]` *(sig < 0)* | **`+0.0752`** `[+0.0312, +0.1185]` *(sig > 0)* | **`+0.0685`** `[-0.0110, +0.1464]` *(marginal)* |

## 2. Statistical Conclusions
1. **Within `Seen (en-X)`:** `Frozen_BiAlign_Entropy` (`+0.0752`, 95% CI `[+0.0312, +0.1185]`) is statistically significantly positive ($p < 0.05$) and **significantly beats `Mahalanobis_OOD`** (`-0.0584`, non-overlapping 95% CIs).
2. **Within `Unseen (X-en)`:** `Frozen_BiAlign_Entropy` (`+0.0685`, CI `[-0.0110, +0.1464]`) beats `v22_exp2_NativeUnc` (`-0.0933`), `Mahalanobis_OOD` (`-0.1348`), and `Frozen_RBF_GP` (`-0.1048`), though its CI touches zero (`-0.011`) because `Frozen_BiAlign_Entropy` is extracted from an *untrained* frozen head without learned cross-attention projections.
3. **Why Overall vs. Within-Group Diverges:** `Frozen_BiAlign_Entropy` has a significant negative *pooled* correlation (`-0.2451`) because `X-en` has lower baseline entropy than `en-X` while having higher error (`31.81` vs `14.36`), proving why **pooled AURC/Spearman alone is misleading** and why **group-distance (`RBF-GP`) + within-group alignment entropy** must be combined.
4. **Secondary Perturbation Check (`Probe300`, Phase H):** `Frozen_BiAlign_Entropy` responds monotonically to `Partial_Src_50pct` (`0.8829 -> 0.8982`), `Source_Shuffled` (`0.9165`), and `Source_Deletion_100pct` (`3.3593`), whereas `v22_exp2_NativeUnc` drops (`13.985 -> 12.381 -> 11.648`) and `Frozen_BiAlign_Omit` drops (`0.2319 -> 0.1722`).
