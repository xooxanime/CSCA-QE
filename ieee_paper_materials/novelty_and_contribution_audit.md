# Novelty and Contribution Audit — CSCA-QE (Parts 8 & 9)

## 1. Novelty & Overlap Matrix

| Method | Architecture | Objectives | Token Sup. | Sent Sup. | Cross-Signal Interaction | Ranking | Uncertainty | Difference from CSCA-QE |
|---|---|---|---|---|---|---|---|---|
| **OpenKiwi** (Kepler 2019) | Predictor-Estimator / NuQE | Word + Sent | Yes | Yes | Shared predictor features only | No | No | No explicit density-DA consistency or LP z-score ranking |
| **COMETKiwi** (Rei 2022) | InfoXLM-L (`560M`) + scalar mix | Sent DA + Word tags | Yes | Yes | Multitask shared encoder only | No | No | Massive WMT pretraining; no cross-signal consistency loss |
| **xCOMET** (Guerreiro 2024) | XLM-R-XL/XXL (`3.5B+`) | MQM spans + Sent | Span MQM | Yes | Span-to-sentence aggregation | No | No | Requires MQM span labels (`0` in IndicQE); no focal/consistency |
| **Zerva et al.** (EMNLP 2022) | COMET + Hetero NLL + MCD | Sent + Aleatoric/Epistemic | No | Yes | None | No | Yes | Reference-based/eval focus; no token error head |
| **CSCA-QE (Ours)** | `MiniLM-L12` (`118M`) / `XLM-R-Base` (`278M`) + AttnPool | Smooth L1/NLL + Focal + Adaptive Cons + Within-LP Rank | Sparse `wtag` (`40%`) | DA (`0-100`) | Stop-grad $\sqrt{\bar{p}_{\text{BAD}}}$ consistency | Within-LP z-score | Hetero NLL | Integrates sparse token + DA + consistency + LP-ranking + uncertainty in compact Indic QE, **and** empirically audits where each fails |

---

## 2. Defensible Research Contributions (Max 4, Evidence-Backed)

CSCA-QE is **honestly framed as an integrated multitask framework and empirical diagnostic study** rather than a fundamentally new neural primitive:

1. **Compact Multitask Indic QE Framework (`v2.2 Exp1`):** Demonstrates that combining lightweight attention pooling, focal token-error loss (`alpha=0.65, gamma=2.0`), and language-pair-balanced sampling on a `118M` `MiniLM-L12` backbone trained on only `2,400` examples achieves `Pooled r = 0.2956 ± 0.0221`, `Calibrated MAE = 17.25 ± 0.19`, and `Token AUROC = 0.5525 ± 0.0254` across 3 seeds, outperforming single-task `E1` (`r = 0.1894`) by `+0.1062` (s42 $\Delta r = +0.0814, p < 10^{-4}$).
2. **Empirical Dissection of Cross-Signal Consistency & Gradient Interference:** Provides controlled evidence (`E3` vs `v21_b` vs `v22_exp2`) that naive bidirectional consistency collapses token `BAD-F1` (`0.3880 -> 0.0850`), while stop-gradient protection (`bad_probs.detach()`) preserves token `BAD-F1` (`0.4877–0.5674`) yet still reveals a fundamental limitation: binary BAD-token density correlates weakly with holistic DA (`r = -0.1331` train, `-0.1062` val).
3. **Diagnostic Audit of Threshold-Calibrated F1 vs. AUROC & Pooled vs. Macro Metrics:** Exposes two methodological pitfalls in multilingual QE: (a) low-threshold calibration (`tau=0.25`) can yield `BAD-F1 = 0.5304` even at sub-random `AUROC = 0.4807`; (b) unseen `X-en` direction shift (`DA 47.20` vs `en-X 70.09`) creates sharp divergence between pooled and macro within-LP correlation.
4. **Honest Evaluation of Heteroscedastic Uncertainty Under Low-Resource Shift:** Shows that while `[0,1]`-normalized heteroscedastic NLL achieves modest `Unc_Spearman` in `E5` (`0.1937`) and `E6/E7` (`0.1789/0.1861`), it collapses in `v2.1/v2.2` (`0.0177`, `-0.0494`, 90% coverage `66.8%`) and degrades `Token_AUROC` (`0.5774 -> 0.4807`).
