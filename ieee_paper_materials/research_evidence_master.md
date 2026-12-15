# Research Evidence Master — CSCA-QE (v1 to v2.2)

Every claim in this package is tagged with its provenance:
- `[VERIFIED FROM SOURCE CODE]`
- `[VERIFIED FROM EXPERIMENT OUTPUT]`
- `[REPORTED IN HISTORICAL DOCUMENTATION]`
- `[LITERATURE VERIFIED]`
- `[RESEARCHER INTERPRETATION]`
- `[UNRESOLVED]`

---

## 1. Master Experiment Inventory (Part 1)

| Exp ID | Version | Architecture Summary | Backbone | Train / Val / Test Split | Trainable Params | Loss Functions | Key Hyperparams | Checkpoint | Eval Script | Key Measured Metrics | Reproducible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e1_regression` | v1 | `[CLS]` pool + Smooth L1 head | `MiniLM-L12` (`384d`) | `train.parquet` (2,400) / `val` (1,000) / `challenge` (2,500; 2,443 valid DA) | Encoder + RegHead | Smooth L1 ($\beta=2.0$) | `lr=3e-5`, `bs=16`, 5 ep, `max_len=128` | `checkpoints/e1_regression/` `[VERIFIED]` | `src/evaluate.py` | Pooled $r=0.1894$, $\rho=0.2119$, MAE=$19.96$, BAD-F1=$0.1188$ `[VERIFIED]` | Yes |
| `e2_multitask` | v1 | `[CLS]` + Smooth L1 + Token Head | `MiniLM-L12` | Same | Encoder + RegHead + TokHead | Smooth L1 + Weighted CE ($w_{\text{BAD}}=3.5$) | Same | `checkpoints/e2_multitask/` | `src/evaluate.py` | Pooled $r=0.2017$, $\rho=0.2270$, MAE=$19.97$, BAD-F1=$0.3880$ `[VERIFIED]` | Yes |
| `e3_consistency` | v1 | `E2` + Bidirectional Consistency | `MiniLM-L12` | Same | Same | `E2` + `CrossSignalConsistencyLoss` (no stop-grad) | `w_cons=0.1` | `checkpoints/e3_consistency/` | `src/evaluate.py` | Pooled $r=0.2002$, $\rho=0.2257$, MAE=$20.03$, BAD-F1=$0.0850$ `[VERIFIED]` | Yes |
| `e4_ranking` | v1 | `E3` + Raw LP Margin Ranking | `MiniLM-L12` | Same | Same | `E3` + `LanguageBalancedRankingLoss` ($m=2.0$) | `w_rank=0.1` | `checkpoints/e4_ranking/` | `src/evaluate.py` | Pooled $r=0.2109$, $\rho=0.2237$, MAE=$19.82$, BAD-F1=$0.0779$ `[VERIFIED]` | Yes |
| `e5_uncertainty` | v1 | `E4` + Heteroscedastic NLL | `MiniLM-L12` | Same | Same (+`out_log_var`) | Heteroscedastic NLL (raw $[0,100]$) + Tok + Cons + Rank | 5 ep | `checkpoints/e5_uncertainty/` | `src/evaluate.py` | Pooled $r=0.3176$, $\rho=0.3642$, MAE=$19.48$, BAD-F1=$0.2984$, Unc $\rho=0.1937$ `[VERIFIED]` | Yes |
| `e6_strong_backbone` | v2 | Mean Pool + v1 Objectives + `[0,1]` NLL | `XLM-R-Base` (`768d`, `278M`) | Same (`2,443` valid DA) | Encoder + Heads | `[0,1]` Hetero NLL + Weighted CE + v1 Cons + v1 Rank | `epochs=3` (`metrics.json`), `s=42` | `experiments/csca_qe_v2/checkpoints/` | `evaluate_v2.py` | Val $r=0.4813$; Test $r=0.3370$, $\rho=0.3454$, MAE=$19.06$, BAD-F1(cal@0.40)=$0.5246$, Unc $\rho=0.1789$ `[VERIFIED]` | Yes |
| `e7_adaptive_consistency` | v2 | `E6` + Adaptive Cons + Focal | `XLM-R-Base` | Same | Same (+`gate_param`) | `[0,1]` NLL + Focal + Adaptive Cons (stop-grad) + v1 Rank | `epochs=3`, `s=42` | `experiments/csca_qe_v2/checkpoints/` | `evaluate_v2.py` | Val $r=0.5049$; Test $r=0.3561$, $\rho=0.3630$, MAE=$18.60$, BAD-F1(cal@0.44)=$0.4877$, Unc $\rho=0.1861$ `[VERIFIED]` | Yes |
| `v21_a1_weighted_ce` | v2.1 | Mean Pool + Smooth L1 + Weighted CE | `MiniLM-L12` | Same | Encoder + Heads | Smooth L1 (`w=30`) + Weighted CE (`w=1.5`) | 3 ep, `s=42` | `experiments/csca_qe_v21/checkpoints/` | `evaluate_v21.py` | Pooled $r=0.1494$, Macro $r=0.2732$, BAD-F1(cal)=$0.5618$ `[VERIFIED]` | Yes |
| `v21_a2_focal_loss` | v2.1 | Mean Pool + Smooth L1 + Focal | `MiniLM-L12` | Same | Same | Smooth L1 (`w=30`) + Focal (`w=1.5`, $\alpha=0.65, \gamma=2.0$) | 3 ep, `s=42,43,44` | `experiments/csca_qe_v21/checkpoints/` | `evaluate_v21.py` | `s42`: Pooled $r=0.2426$, Macro $r=0.3122$, BAD-F1=$0.5369$, AUROC=$0.5815$ `[VERIFIED]` | Yes |
| `v21_b_adaptive_consistency` | v2.1 | `A1` + Adaptive Cons (stop-grad) | `MiniLM-L12` | Same | Same (+`gate`) | `A1` + `RefinedAdaptiveConsistencyLoss` (`w=0.20`) | 3 ep, `s=42` | `experiments/csca_qe_v21/checkpoints/` | `evaluate_v21.py` | Pooled $r=0.0841$, Macro $r=0.2525$, BAD-F1=$0.4237$ `[VERIFIED]` | Yes |
| `v21_c_language_ranking` | v2.1 | `A1` + Within-LP Z-Score Ranking | `MiniLM-L12` | Same | Same | `A1` + `ImprovedLanguageRankingLoss` (`w=0.20`) | 3 ep, `s=42` | `experiments/csca_qe_v21/checkpoints/` | `evaluate_v21.py` | Pooled $r=0.1591$, Macro $r=0.2841$, BAD-F1=$0.4901$ `[VERIFIED]` | Yes |
| `v21_d_full_csca_v21` | v2.1 | Full v2.1 (Mean + NLL + Cons + Rank) | `MiniLM-L12` | Same | Same | `[0,1]` NLL + Weighted CE + Adaptive Cons + Rank | 3 ep, `s=42` | `experiments/csca_qe_v21/checkpoints/` | `evaluate_v21.py` | Pooled $r=0.1804$, Macro $r=0.3031$, BAD-F1=$0.5674$, AUROC=$0.4752$, Unc $\rho=0.0177$ `[VERIFIED]` | Yes |
| `v22_exp1_attn_focal` | v2.2 | Attn Pool + Smooth L1 + Focal + LP-Bal Sampling | `MiniLM-L12` | Same | Encoder + AttnPool + Heads | Smooth L1 (`w=20`) + Focal (`w=2`) | 2 ep, `bs=32`, `lr=5e-5`, `s=42,43,44` | `experiments/csca_qe_v22/checkpoints/` | `evaluate_v22.py` | 3-seed: Pooled $r=0.2956\pm0.0221$, $\rho=0.2900\pm0.0112$, MAE\_cal=$17.25\pm0.19$, AUROC=$0.5525\pm0.0254$, BAD-F1(cal)=$0.5430\pm0.0278$ `[VERIFIED]` | Yes |
| `v22_exp2_full_csca` | v2.2 | Attn Pool + NLL + Focal + Cons + Rank + Bal | `MiniLM-L12` | Same | Same (+`gate`) | `[0,1]` NLL (`w=25`) + Focal (`w=2`) + Cons (`0.15`) + Rank (`0.20`) | 2 ep, `bs=32`, `lr=5e-5`, `s=42` | `experiments/csca_qe_v22/checkpoints/` | `evaluate_v22.py` | Pooled $r=0.1971$, Macro $r=0.2751$, MAE\_cal=$17.72$, AUROC=$0.4807$, Unc $\rho=-0.0494$ `[VERIFIED]` | Yes |
| `COMETKiwi` (External) | Ext | InfoXLM-Large (`560M`) | `wmt22-cometkiwi-da` | Pretrained external (eval on `2,443`) | None | Pretrained | Official checkpoint | HuggingFace cache | `eval_cometkiwi_matched.py` | Pooled $r=0.6698$, $\rho=0.6738$, MAE=$15.30$, Macro $r=0.6142$, Cross-Lingual $r=0.9128$ `[VERIFIED]` | Yes |

---

## 2. Reconstructed Research Problem (Part 2)
1. **Why sentence-level QE alone is insufficient:** A single scalar DA score obscures where errors occur (`wtag` OK/BAD) and cannot localize post-editing effort. `[RESEARCHER INTERPRETATION]`
2. **Why token-level OK/BAD prediction helps:** Word-level tags identify localized mistranslations, omissions, and hallucinations, aiding human post-editors. `[LITERATURE VERIFIED]`
3. **Empirical relationship between DA and BAD-token density:** Ground-truth correlation between `da_mean` and `sig_bad_density` is **weak** (`train r = -0.1331`, `val r = -0.1062`, `en-ta r = -0.0388`) `[VERIFIED FROM EXPERIMENT OUTPUT]`. Thus, binary BAD-token density is **not** strictly proportional to holistic DA degradation—explaining why rigid bidirectional consistency (`E3`, `E4`) collapsed token `BAD-F1` (`0.0850`, `0.0779`) and why even stop-gradient consistency (`v21_b`, `v22_exp2`) degraded sentence correlation!
4. **Why language-pair imbalance matters:** `train.parquet` has 480 examples each for `en-{ta,ml,mr,hi}` vs 240 for `en-{gu,te}`, and `challenge.parquet` introduces unseen `X-en` directions (`et-en`, `ne-en`, `si-en`) with a 22.89-point lower DA mean (`47.20` vs `70.09`). `[VERIFIED FROM EXPERIMENT OUTPUT]`
5. **Why uncertainty estimation matters—and what failed:** Heteroscedastic NLL (`E5`, `E7`) showed modest overall uncertainty-error correlation (`0.1937`, `0.1861`), but in `v2.1`/`v2.2` (`V21-D`, `v22_exp2`) collapsed (`0.0177`, `-0.0494`, 90% interval coverage `66.8%`). `[VERIFIED FROM EXPERIMENT OUTPUT]`
