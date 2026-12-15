# IEEE Manuscript Blueprint — CSCA-QE (Part 10)

## A. Title Candidates (5) & Recommendation
1. *CSCA-QE: Cross-Signal Consistency-Aware Multitask Quality Estimation for Multilingual Indic Machine Translation* **(RECOMMENDED)**
2. *Joint Sentence- and Token-Level Quality Estimation for Low-Resource Indic Machine Translation: An Empirical Study of Consistency, Ranking, and Uncertainty*
3. *Evaluating Cross-Signal Consistency and Language-Balanced Optimization in Compact Multilingual Quality Estimation*
4. *CSCA-QE: Integrating Token Error Detection and Sentence Quality Estimation Under Cross-Lingual Distribution Shift*
5. *Diagnostic Analysis of Multitask Consistency, Focal Token Supervision, and Heteroscedastic Uncertainty in Indic Machine Translation Quality Estimation*

## B. Structured Evidence-Based Abstract
Machine translation quality estimation (QE) for low-resource Indic languages requires models that are both computationally compact and informative beyond a single scalar score. We present **CSCA-QE** (*Cross-Signal Consistency-Aware Quality Estimation*), a multitask framework that jointly models sentence-level Direct Assessment (DA) quality and token-level OK/BAD error distributions on compact multilingual encoders (`MiniLM-L12`, 118M; `XLM-R-Base`, 278M) trained on `2,400` English-to-Indic (`en-X`) examples from IndicQE-APE and evaluated on a matched `2,500`-example (`2,443` valid DA) multilingual challenge slice including unseen reverse (`X-en`) directions. We systematically investigate four architectural mechanisms across versions v1–v2.2: (1) protected token-level supervision using focal loss and class weighting, (2) cross-signal consistency between predicted sentence degradation and aggregated token error density, (3) language-balanced within-pair ranking, and (4) heteroscedastic uncertainty estimation. Across three random seeds, our compact `v2.2 Exp1` configuration (lightweight attention pooling, Smooth L1 regression, focal token loss, and language-pair-balanced sampling) achieves a pooled Pearson correlation of `0.2956 ± 0.0221`, Spearman `0.2900 ± 0.0112`, calibrated MAE `17.25 ± 0.19`, and token AUROC `0.5525 ± 0.0254`, significantly outperforming single-task regression (`r = 0.1894`, $p < 10^{-4}$). With an `XLM-R-Base` backbone (`E7`), CSCA-QE reaches `r = 0.3561` (`MAE = 18.60`). Crucially, controlled ablations reveal key negative findings: naive bidirectional consistency collapses token BAD-F1 (`0.3880 -> 0.0850`), ground-truth binary BAD density correlates weakly with sentence DA (`r = -0.1331`), and heteroscedastic uncertainty collapses in v2.1/v2.2 (`Unc-Error Spearman = -0.0494`), while remaining far behind large external `COMETKiwi` (`560M`, `r = 0.6698`).

## C. IEEE Keywords
`Machine Translation Quality Estimation`, `Indic Languages`, `Multitask Learning`, `Cross-Signal Consistency`, `Token-Level Error Detection`, `Heteroscedastic Uncertainty`, `Multilingual Generalization`.

## D–L. Section-by-Section Argument Outline
- **I. Introduction:** Motivation for compact Indic QE (`en-ta/ml/mr/hi/gu/te` + unseen `et/ne/si-en`), limits of scalar DA alone, 4 grounded contributions, and explicit honesty about negative ablation findings.
- **II. Related Work:** Sentence/word QE (`OpenKiwi`, `TransQuest`, `COMETKiwi`, `xCOMET`, `UniTE`), Indic benchmarks (`IndicQE-APE`, `WMT23/24 QE`), uncertainty & calibration (`Glushkova 2021`, `Zerva 2022/2024`), bias & metric pitfalls (`Behnke 2022`, `Fomicheva & Specia 2019`).
- **III. Problem Formulation & Dataset Protocol:** Exact split definitions (`2,400` train, `3,081` val, `2,443` matched challenge), `40%` `wtag` sparsity, and `en-X` vs `X-en` distribution shift (`70.09` vs `47.20`).
- **IV. Methodology (CSCA-QE Architecture):** Encoder, pooling evolution (`CLS` $\to$ Mean $\to$ Attention), regression/NLL head, focal token head, v1 vs v2.1/v2.2 stop-gradient adaptive consistency, within-LP z-score ranking.
- **V. Experimental Setup:** Exact hyperparams, validation-only calibration, matched evaluation, paired bootstrap (`B=5,000`, Holm-Bonferroni), external `COMETKiwi` capacity disclosure.
- **VI. Results & Ablation Analysis:** Main table, 3-seed results, controlled ablations (`V21-D`, `no_cons`, `no_rank`, `no_unc`, `v22_exp1`, `v22_exp2`), per-LP (`en-te` failure), token AUROC vs threshold-calibrated F1 illusion, uncertainty collapse.
- **VII. Threats to Validity & Limitations:** Small training size (`2,400`), `wtag` sparsity (`40%`), unseen `X-en` shift, weak DA–BAD-density link (`r = -0.1331`), threshold sensitivity, non-matched external `COMETKiwi` size (`560M`).
- **VIII. Conclusion:** Summary of verified findings; no unimplemented future components claimed as contributions.
