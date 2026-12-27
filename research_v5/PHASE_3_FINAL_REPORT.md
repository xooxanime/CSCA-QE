# Phase 3 Consolidated Report: Length-Controlled Bilingual Semantic Sensitivity & Research Novelty Validation

**Workspace:** `research_v5/` (non-destructive; test labels locked; all experiments run on `val.parquet`).  
**Date:** 2026-12-25

---

## 1. Answers to Primary Research Questions (RQ1–RQ5)

- **RQ1 (How much apparent QE performance is explained by language & length?):**  
  A substantial majority. On `val.parquet` (`N = 3,050`), **length alone (`C4_len_only_gbr`, `MAE=12.999, r=0.420`) beats MiniLM-L12 (`MAE=13.764, r=0.352`)**, and `C5_lp_len_gbr` reaches `MAE=12.311, r=0.528`. After residualizing both `Y` and `Q` on `(length, LP)` ([residual_quality.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/residual_quality.csv)), MiniLM retains only `residual_r = 0.135–0.203` (`inc R² = 1.6%–3.6%`) and XLM-R E7 retains `residual_r = 0.225` (`inc R² = 4.5%`) on matched `N = 1,200`.
- **RQ2 (Can compact multilingual QEs distinguish correct bilingual associations when surface characteristics are controlled?):**  
  **Barely or not at all.** Under `domain_joint_len_ctrl` `2×2` matching ([matching_accuracy.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/matching_accuracy.csv)), **XLM-R E7 scores `0.5391`** (`95% CI [0.474, 0.604]`, `p = 0.255` vs 0.50 chance; `strict_4way = 0.0304`), and the 3 MiniLM seeds average `0.513` (`0.404, 0.609, 0.526`).
- **RQ3 (Does crossed-pair discrimination reveal failures hidden by Pearson/Spearman?):**  
  **Yes.** `XLM-R E7` achieves `raw_r = 0.464` on `val_1200` and `0.725` on `random` `2×2` matching, yet collapses to `0.539` (`strict_4way = 0.030`) once domain and length are controlled, and scores `48.7%` on length-matched semantic mismatches and `34.8%` on entity substitutions.
- **RQ4 (Is there sufficient evidence to justify controlled training with length-matched negatives?):**  
  **Yes, as a diagnostic-motivated controlled experiment (`T1` vs `T3` vs `T5`)**, provided we run a small GPU-feasible subset first rather than blindly scaling.
- **RQ5 (How does this differ from existing bias mitigation & contrastive QE?):**  
  *Sun et al. (ACL 2020)* diagnosed unimodal shortcuts; *Behnke et al. (ACL 2022)* and *Huang et al. (ACL 2023)* mitigated monolingual bias using auxiliary/contrastive negatives; *Penalizing Length (arXiv:2510.22028)* studied long-text penalties; *Winoground (Thrush et al., CVPR 2022)* introduced `2×2` crossed-pair group scoring. Our **unique angle** is combining **Winoground-style length+domain-controlled `2×2` matching** with **residual quality (`Y_res vs Q_res`)** to expose length/domain confounding in low-resource Indic MTQE (`IndicQE-APE`), and testing length-matched `L_match` (`T5`) against random-negative contrastive/ranking (`T2/T4`).

---

## 2. Final Decision Answers (1–10)

1. **Are earlier mismatch findings reproducible?** **Yes**, across all 3 MiniLM seeds (`42, 43, 44`), XLM-R E7, and 5 repeats of `N1–N10` and `2×2` matching.
2. **Are they caused by an implementation error?** **No.** [verify_input_correctness.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/scripts/verify_input_correctness.py) verified `100%` `input_ids` change, hidden-state changes, `eval()` determinism, and clean checkpoint loading.
3. **Does the effect remain under strict length and domain controls?** **Yes**—in fact, it gets *worse*: `XLM-R E7` drops from `0.725` (`random`) to `0.539` (`p = 0.255`) under `domain_joint_len_ctrl`.
4. **Do MiniLM and XLM-R demonstrate measurable bilingual interaction?** **Weakly:** XLM-R E7 shows `0.626` on numeral corruption (`N9`) and `residual_r = 0.225` (`p = 3.5e-15`), while MiniLM shows almost none (`residual_r = 0.135–0.203`, `N9 = 0.478–0.544`).
5. **Can simple statistical baselines explain their performance?** **Mostly yes:** `C5_lp_len_gbr` (`MAE=12.311, r=0.528`) captures >90% of the signal, leaving only `1.6%–4.5%` incremental `R²` for the neural models.
6. **Is crossed-pair matching already established in existing literature?** **Yes**, in vision-language (*Winoground*, Thrush et al. CVPR 2022) and conceptually related to contrastive QE (*Huang et al., ACL 2023*). Do not claim it as a brand-new invention.
7. **What exact contribution remains available?** **(1) Diagnostic/Empirical:** Proving length+LP confounding, chance-level `2×2` matching under domain+length control, and `Y_res vs Q_res` decomposition on IndicQE-APE; **(2) Methodological (pending `T0–T5`):** Length-matched `2×2` matching loss (`T5` vs `T2/T4`).
8. **Should we conduct `T0–T5` training experiments?** **YES — Recommend `MODIFY` (proceed with a focused `T1, T2, T3, T5` subset on GPU or 1-seed MiniLM pilot first, with user approval).**
9. **Expected computational requirement:** ~22–55 min/run on CPU (~16–20h for full 3-seed `T0–T6`); ~15–20 min total on a single CUDA GPU.
10. **Most defensible direction:** **Both, led by Diagnostic Research** (the empirical diagnostic findings are already publication-grade; `T1/T2/T3/T5` training adds methodological weight if it improves `domain_joint_len_ctrl` matching and `Y_res` correlation without hurting `da_mean` MAE).

**Final Recommendation:** **MODIFY** — Proceed to a focused, user-approved controlled training pilot (`T1, T2, T3, T5` on 1 seed first) anchored by the Phase 3 diagnostic framework.

---

## 3. Generated Figures (`research_v5/figures/`)
- [matching_performance_by_model.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/matching_performance_by_model.png)
- [interaction_margin_distributions.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/interaction_margin_distributions.png)
- [correlation_vs_matching_accuracy.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/correlation_vs_matching_accuracy.png)
- [length_controlled_performance.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/length_controlled_performance.png)
- [per_language_sensitivity.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/per_language_sensitivity.png)
- [residual_predictive_information.png](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/figures/residual_predictive_information.png)
