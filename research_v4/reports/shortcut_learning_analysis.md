# Phase 2: Shortcut Learning & Bilingual Sensitivity Analysis

---

## 1. Feature-Shuffling & Removal Controls ([shortcut_controls.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/shortcut_controls.csv))

Evaluated on `val.parquet` (`3,050` valid DA rows, 5-fold source-grouped CV):

| Control Condition | Ridge MAE / r | GBR MAE / r | GBR Macro-r | Interpretation |
|---|---:|---:|---:|---|
| `full_C13_Qs_tok_len_lp` | 12.736 / 0.483 | 12.042 / 0.550 | 0.436 | Full meta-model |
| `no_token_C11_Qs_len_lp` | 12.803 / 0.480 | 12.062 / 0.550 | 0.436 | Removing all 22 token features changes nothing |
| `shuffle_tok_within_LP_len` | 12.825 / 0.477 | 12.169 / 0.543 | 0.430 | Shuffling tokens barely changes anything |
| `no_length_C9_Qs_lp` | 13.295 / 0.420 | 13.149 / 0.420 | 0.245 | Removing length destroys `Macro-r` (`0.436 → 0.245`) |
| `shuffle_len_within_LP` | 13.322 / 0.417 | 13.175 / 0.421 | 0.248 | Identical drop to removing length |
| `no_Qs_C5_lp_len` | 13.209 / 0.441 | 12.311 / 0.528 | 0.411 | Removing `Qs` loses only `0.25` MAE |
| `shuffle_Qs_within_LP` | 13.210 / 0.441 | 12.331 / 0.528 | 0.409 | Shuffling `Qs` within LP matches removing `Qs` |
| `shuffle_LP` | 12.806 / 0.480 | 12.042 / 0.553 | 0.439 | `language_pair` is redundant because script-specific `mt_subword_per_word` encodes LP! |

---

## 2. Inference-Only Bilingual Sensitivity Probes ([bilingual_sensitivity_probes.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/bilingual_sensitivity_probes.csv))

Tested on a stratified `480`-row validation subset (`80` per LP × 6 LPs) with guaranteed derangements (zero exact source or MT collisions):

| Model | Condition | Mean ± Std | Shift vs Orig | Mean \|Diff\| | `r` with Orig | Pair Acc (`Q_orig > Q_corrupt`) | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniLM v2.2 Exp1** | `A_original_paired` | 76.63 ± 8.05 | 0.00 | 0.00 | 1.0000 | — | — |
| | `B_shuffled_src_same_mt` | 76.69 ± 7.87 | +0.06 | 7.64 | 0.2419 | **0.483** | 0.495 |
| | `C_same_src_shuffled_mt` | 76.71 ± 7.83 | +0.07 | 2.14 | **0.9144** | **0.502** | 0.497 |
| | `D_source_only` | 71.55 ± 6.06 | -5.08 | 5.63 | **0.7234** | — | — |
| | `E_mt_only` | 84.68 ± 5.05 | +8.05 | 8.91 | 0.3199 | — | — |
| | `F_len_matched_mismatched` | 77.17 ± 7.93 | +0.53 | 2.10 | **0.9329** | **0.406** | 0.480 |
| **XLM-R-Base v2 E7** | `A_original_paired` | 80.31 ± 7.47 | 0.00 | 0.00 | 1.0000 | — | — |
| | `B_shuffled_src_same_mt` | 79.10 ± 7.87 | -1.21 | 5.20 | 0.4856 | **0.512** | 0.542 |
| | `C_same_src_shuffled_mt` | 79.03 ± 7.76 | -1.27 | 3.90 | 0.7435 | **0.606** | 0.551 |
| | `D_source_only` | 70.10 ± 6.33 | -10.21 | 10.67 | 0.5219 | — | — |
| | `E_mt_only` | 85.17 ± 5.29 | +4.86 | 5.39 | 0.5902 | — | — |
| | `F_len_matched_mismatched` | 80.47 ± 7.25 | +0.16 | 2.92 | **0.8274** | **0.492** | 0.494 |

---

## 3. Causal Interpretation (Shortcut Learning vs OOD Effects)

- **Conditions D (`source_only`) and E (`mt_only`)** are OOD structural inputs (missing `[SEP]` segment), which explains the `-5 to -10` and `+5 to +8` global mean shifts.
- **However, Conditions B, C, and F** are **in-distribution** `(source, mt)` pairs from the exact same language pair! Yet:
  - **MiniLM v2.2 Exp1** has **`r = 0.9144`** with original scores when the MT is completely replaced (`C`), **`r = 0.9329`** when replaced with a length-matched wrong MT (`F`), and **`PairAcc = 0.406–0.502`** (at or below random chance!). Meanwhile `D_source_only` retains `r = 0.7234`. Thus, **MiniLM v2.2 Exp1 behaves predominantly as a source-side difficulty/length estimator** rather than a bilingual semantic adequacy model.
  - **XLM-R-Base E7** shows slightly better MT sensitivity on `C` (`PairAcc = 0.606`), **but collapses to chance (`PairAcc = 0.492`, `r_orig = 0.8274`) once MT length is matched (`F`)**, proving that even XLM-R E7 relies heavily on **source features and target length** rather than bilingual semantic alignment!
