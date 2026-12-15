# Ablation and Failure Analysis — CSCA-QE (Part 7)

All ablation metrics are `[VERIFIED FROM EXPERIMENT OUTPUT]` (`v22_ablation_comparison.csv`, `results/ablation_results.csv`).

## 1. Controlled Ablation Table (`v2.1` and `v2.2` on MiniLM-L12, `s=42`)

| Variant | Change | Pooled $r$ | Macro LP $r$ | BAD-F1 (Cal) | Token AUROC | Unc $\rho$ |
|---|---|---:|---:|---:|---:|---:|
| `v21_d_full_csca_v21_s42` | Full v2.1 (Mean + NLL + Cons + Rank) | 0.1804 | 0.3031 | 0.5674 | 0.4752 | 0.0177 |
| `v21_ablation_no_cons_s42` | Remove Adaptive Consistency | 0.1661 | 0.2936 | 0.5674 | 0.4712 | -0.0049 |
| `v21_ablation_no_rank_s42` | Remove Within-LP Ranking | 0.1896 | **0.3041** | 0.5674 | 0.4814 | 0.0246 |
| `v21_ablation_no_unc_s42` | Remove Heteroscedastic NLL (Smooth L1) | 0.1268 | 0.2599 | 0.4658 | **0.5835** | 0.0000 |
| `v22_exp1_attn_focal_s42` | Attn Pool + Smooth L1 + Focal + LP-Balanced | **0.2708** | 0.2240 | 0.5573 | **0.5774** | 0.0000 |
| `v22_exp2_full_csca_s42` | Add Hetero NLL + Cons + Rank to Exp1 | 0.1971 | 0.2751 | 0.5304 | 0.4807 | -0.0494 |

---

## 2. Failure Analysis: Answers to All 10 Diagnostic Questions

1. **Why v1 consistency (`E3`, `E4`) collapsed token BAD-F1 (`0.3880 -> 0.0850`):** `src/consistency_loss.py` had **no `stop_gradient`** on `token_logits`. Since mean training DA is `76.09`, consistency gradients pushed `p(BAD)` toward 0 to match low sentence degradation (`1 - 0.76 = 0.24`). `[VERIFIED FROM SOURCE CODE]`
2. **Effect of bidirectional gradients:** Token error detection and sentence regression interfered destructively, collapsing BAD recall.
3. **Why `stop_gradient` (`bad_probs.detach()`) was introduced:** Introduced in `v2 (E7)` / `v2.1` (`adaptive_consistency_v21.py:55-56`) to shield the token head from regression dominance.
4. **Did `stop_gradient` solve the problem?** **Only partially.** It prevented `BAD-F1` collapse in `E7` (`0.4877`) and `V21-B` (`0.4237`), **but** consistency still hurt pooled sentence $r$ (`v21_a1 0.1494 -> v21_b 0.0841`; `v22_exp1 0.2708 -> v22_exp2 0.1971`) because ground-truth `da_mean` and `sig_bad_density` only correlate at `r = -0.1331` (train) and `-0.1062` (val).
5. **Why ranking reduced pooled $r$ in some configs:** `ImprovedLanguageRankingLoss` optimizes *within-LP* relative ordering (`Macro_r` rose `0.2240 -> 0.2751` in `v22_exp2`), which can de-emphasize between-LP global scale (`Cross_Lingual_r` dropped `+0.2964 -> -0.1350`). Removing ranking in `v21_ablation_no_rank` actually slightly *improved* `Pooled_r` (`0.1804 -> 0.1896`) and `Macro_r` (`0.3031 -> 0.3041`).
6. **Why uncertainty did not consistently improve reliability:** In `v1 (E5)` and `v2 (E6/E7)`, heteroscedastic NLL helped overall `Unc_Spearman` (`0.1937`, `0.1789`, `0.1861`), whereas in `v2.1/v2.2` (`V21-D`, `v22_exp2`) it collapsed (`0.0177`, `-0.0494`, 90% coverage `66.8%`, `AURC=18.37` worse than `17.00`), while **hurting `Token_AUROC`** (`0.5835 -> 0.4752` in `v21_d` vs `no_unc`; `0.5774 -> 0.4807` in `v22_exp2` vs `exp1`)!
7. **Threshold-calibrated BAD-F1 illusion:** `v22_exp2` has `Token_AUROC = 0.4807` (below random `0.50`) and `BAD_F1@0.50 = 0.0003`, yet achieves `BAD_F1_Cal = 0.5304` at `threshold = 0.25` simply because predicting almost all tokens as `BAD` yields high recall against the ~36% BAD base rate.
8. **Pooled Pearson concealing language-direction shift:** `challenge` pools `en-X` (DA `70.09`) with unseen `X-en` (DA `47.20`), so cross-pair mean offsets can raise or lower `Pooled_r` independently of `Macro_r`.
9. **Why `en-te` (Telugu) behaved poorly:** Across *all* models (`MiniLM`, `E6`, and even `COMETKiwi`), `en-te` has the lowest correlation (`MiniLM v22_s42: -0.0160`; `E5: 0.0391`; `E6: 0.0366`; `COMETKiwi: 0.1666`), reflecting low training count (`240` rows in `train.parquet`), tight DA variance (`std=13.61`), and Dravidian script/annotation noise (`Annotator_Std_Mean = 3.45`).
10. **Complementary vs. conflicting supervision:** Token classification + Smooth L1 (`E2`, `v21_a2`, `v22_exp1`) is **complementary** (`AUROC = 0.5525–0.5815`, `Pooled_r = 0.2956 ± 0.0221`), whereas forcing rigid density-DA consistency + heteroscedastic NLL (`v22_exp2`) is **conflicting** (`AUROC = 0.4807`, `Pooled_r = 0.1971`).

## 3. Component Verdict Classification
- **Successful:** Lightweight Attention Pooling + Focal Token Loss + LP-Balanced Sampling (`v22_exp1`, 3-seed `MAE_Cal = 17.25 ± 0.19`, `r = 0.2956 ± 0.0221`); Stronger XLM-R-Base backbone (`E6/E7`, `r = 0.3370 / 0.3561`).
- **Partially Successful:** Stop-gradient Adaptive Consistency (preserved `BAD-F1` in `E7`, improved `Macro_r` in `v22_exp2`, but hurt `Pooled_r` and `AUROC`); Heteroscedastic NLL (helped `E5` and `E6/E7`, collapsed in `v2.1/v2.2`).
- **Unsuccessful:** Bidirectional v1 consistency without stop-gradient (`E3`, `E4`); raw BAD-token density as a universal DA proxy.
- **Not Independently Established:** `ImprovedLanguageRankingLoss` (`v21_ablation_no_rank` matched or beat `v21_d`).
