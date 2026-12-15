# Architecture-Level Experimental Evidence (Zero-Training Probing)

All probes were executed on frozen `v22_exp1_attn_focal_s42` representations (`experiments/csca_qe_c2/representations/reps_s42.npz`) and checkpoint (`v22_exp1_attn_focal_s42_best.pt`) via `research_architecture/probe_bottlenecks.py`.

## 1. Language-Identity Dominance Probe (`Z_ev`, `N=2,500`, 384-d)
- **9-Class Language-Pair Linear Probe (5-fold CV)**: **`59.36% ± 1.58%`** accuracy (vs. 11.1% chance).
- **Binary Seen (`en-X`) vs. Unseen (`X-en`) Linear Probe**: **`90.08%`** accuracy!
- **Variance Decomposition (Ridge $R^2$)**:
  - Variance of `Z_ev` explained by Language-Pair ID alone: **`7.77%`** (`0.0777`).
  - Variance of `Z_ev` explained by Human DA score alone: **`2.43%`** (`0.0243`).
  - *Interpretation*: The pooled 384-d representation encodes **3.2× more variance for language-direction identity than for translation quality**, explaining why `en-X` vs `X-en` shifts dominate the linear regression head.

## 2. Source-Necessity / Partial-Input Fluency Bias Probe (`n=300` Challenge Samples)
| Input Condition | Pred Mean | `r(DA_true, pred)` | `r(orig, ablated)` | `mean|orig - ablated|` |
| :--- | :---: | :---: | :---: | :---: |
| **Original `(src, mt)`** | `74.04` | `0.2653` | `1.0000` | `0.00` |
| **Shuffled `(wrong_src, mt)`** | `74.69` | `0.1910` | `0.1647` | `8.80` |
| **Target-Only `('', mt)`** | `80.89` | **`0.3864`** | `0.3040` | — |

- **Critical Discovery**: Removing the source sentence completely (`Target-Only ('', mt)`) **increases** correlation with human DA from `0.2653` to **`0.3864`**, and pairing MT with a **random wrong source sentence** (`Shuffled`) still yields `mean = 74.69` and `r = 0.1910`!
- *Caveat*: This probe measures sensitivity on a 300-sample subset of `v22_exp1_s42`; it does not by itself prove causality for all architectures, but it directly demonstrates that concatenated `[CLS] src [SEP] mt` MiniLM-L12 learns a **strong target-fluency shortcut** rather than source-grounded adequacy.

## 3. Challenge Difficulty Axis Stratification (`v22_exp1_s42`)
- `axis_a1` (`n=957`, DA=`57.45`, pred=`74.42`): $r = 0.1801$, MAE = `17.73`
- `axis_a2` (`n=691`, DA=`55.18`, pred=`72.88`): $r = 0.2792$, MAE = `20.47`
- `axis_a3` (`n=744`, DA=`55.29`, pred=`72.99`): $r = 0.2165$, MAE = `21.26`
- `axis_a4` (`n=254`, DA=`65.32`, pred=`74.52`): $r = 0.2221$, MAE = `13.48`
Across all 4 hard axes, `v22_exp1` systematically over-predicts (`72.9–74.5` vs `55.2–65.3`), confirming fluency-driven optimism on hard errors.
