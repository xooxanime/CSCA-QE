# Unresolved Questions, Discrepancy Register & Quality Control (Part 13)

## 1. Discrepancy Register

| # | Issue | Evidence | Severity | Consequence for Paper | Recommended Resolution |
|---|---|---|---|---|---|
| 1 | **`E6`/`E7` Epoch Count Mismatch** | `v22_comparison.csv` lists `E6` as `5` epochs, whereas `e6_strong_backbone_metrics.json` and `e7_adaptive_consistency_metrics.json` record `epochs: 3`. | **Medium** | Incorrect training budget reporting in tables if `v22_comparison.csv` is copied blindly. | Report **`3` epochs** (verified directly from `e6_strong_backbone_metrics.json` and `e7_adaptive_consistency_metrics.json`). |
| 2 | **`E6` Backbone Attribution** | Historical summaries sometimes grouped `E6` with `MiniLM-L12`; `e6_strong_backbone_metrics.json` proves `backbone = FacebookAI/xlm-roberta-base`. | **High** | Comparing `XLM-R-Base` (`278M`) directly as a `MiniLM` (`118M`) improvement would be invalid. | Explicitly separate `MiniLM-L12` (`118M`) and `XLM-R-Base` (`278M`) rows in all tables. |
| 3 | **Token `BAD-F1` Calibration Thresholds Vary Across Versions** | `v1` reports uncalibrated `@0.50`; `v2 (E6/E7)` calibrates `@0.40/@0.44`; `v2.1` calibrates `@0.20–0.48`; `v2.2` applies temp scaling `T=0.20–0.28` + `@0.25`. | **High** | `BAD-F1_Cal = 0.5304` on `v22_exp2` hides sub-random `Token_AUROC = 0.4807`. | Always report `Token_AUROC` / `AUPRC` alongside `BAD-F1@0.50` and `BAD-F1_Cal` with explicit threshold & `T`. |
| 4 | **`v2.2` `Exp2` Single-Seed Only** | `v22_exp1` has 3 seeds (`42, 43, 44`), whereas `v22_exp2_full_csca` has only seed `42`. | **Medium** | Cannot compute multi-seed std for `v22_exp2`. | Mark `v22_exp2` explicitly as single-seed (`s=42`) in all tables and text. |
| 5 | **v1 `Macro LP r` Missing for `E3`/`E4`** | `results/final_comparison.csv` and `ablation_results.csv` record pooled $r$ and `cross_lingual_r` for `E3`/`E4`, not `Macro LP r`. | **Low** | Minor gap in v1 full-table symmetry. | Report `N/A` for `E3`/`E4` `Macro LP r`; do not fabricate. |

---

## 2. Final 12-Question Quality Control Audit
1. **Is the original CSCA-QE research problem clearly defined?** Yes (joint sentence DA + token OK/BAD QE with consistency, ranking, and uncertainty).
2. **Is the architecture accurately reconstructed?** Yes, verified across `src/model.py`, `model_v2.py`, `model_v21.py`, `model_v22.py`.
3. **Are all mathematical equations consistent with code?** Yes, every variable and detach/clamp behavior matches exact source lines.
4. **Are datasets and splits correctly described?** Yes (`2,400` train, `3,081` val, `2,500`/`2,443` matched challenge).
5. **Are all reported results traceable to actual output files?** Yes (`verified_dump.txt`, `v22_*.csv`, `*_metrics.json`, `results/*.csv`).
6. **Are comparisons statistically fair?** Yes, when `MiniLM-L12` (`118M`), `XLM-R-Base` (`278M`), and `COMETKiwi` (`560M`) are clearly separated on the identical `2,443` slice.
7. **Are negative results included?** Yes (`E3/E4` BAD-F1 collapse, `V21-D` & `v22_exp2` pooled $r$ & uncertainty collapse, `en-te` failure, `r = -0.1331` DA-BAD correlation).
8. **Are claims of novelty defensible?** Yes, framed honestly as an integrated framework + diagnostic study, not a novel neural primitive.
9. **Are references real and verified?** Yes, 17 verified papers.
10. **Are there unresolved discrepancies?** Documented in the 5-row Discrepancy Register above (`[UNRESOLVED]` only where `E3/E4` Macro $r$ was not logged).
11. **Can another researcher reproduce principal experiments?** Yes, via `reproducibility_manifest.md`.
12. **Is the research sufficiently coherent for an IEEE manuscript?** **Yes**, provided the paper is framed as a rigorous multitask framework + empirical diagnostic study (highlighting both `v22_exp1`/`E7` gains and the honest negative findings on consistency and uncertainty).
