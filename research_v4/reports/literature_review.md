# Phase 2: Fresh Literature Review (Directions A, B, C)

All searches conducted on primary venues (ACL Anthology, EMNLP, WMT, TACL, ICML, NeurIPS, arXiv). No references fabricated.

---

## Direction A: Missing-Label-Aware Multilingual Multitask MTQE
- **Exact Problem:** Handling 60–90% missing word-level `OK/BAD` labels and non-random selection bias (`alope-rl` lower-DA subset) in joint sentence+word QE.
- **Closest Papers:**
  - *COMETKiwi* (Rei et al., WMT 2022, [aclanthology.org/2022.wmt-1.60](https://aclanthology.org/2022.wmt-1.60/)) — standard multitask sentence+word QE with masked token loss.
  - *xCOMET* (Guerreiro et al., TACL 2024, [aclanthology.org/2024.tacl-1.54](https://aclanthology.org/2024.tacl-1.54/)) — large-scale sentence+MQM span QE.
  - *Rethinking Word-level QE from Human Judgement* (Huang et al., Findings of ACL 2023) — word-tag noise vs human judgment.
  - *IndicQE-APE* (Kanojia et al., WMT 2026, [aclanthology.org/2026.wmt-main.19](https://aclanthology.org/2026.wmt-main.19/)) — introduces the exact benchmark & `axis_a4` conflict.
- **Novelty Risk:** High. Standard masking of missing auxiliary labels in multitask learning is textbook practice, not a publishable algorithm unless coupled with a principled missing-not-at-random (MNAR) / selection-bias correction that demonstrably improves over masked multitask on strong backbones.

## Direction B: Language-Specific / Hierarchical Calibration & Shortcut Learning in Multilingual QE
- **Exact Problem:** Multilingual QE models (both MiniLM-L12 and XLM-R-Base E7) exhibit severe cross-lingual offset drift, rely heavily on **sentence length** and **source-side** cues (`PairAcc = 0.406–0.492` on length-matched wrong MTs), and are outperformed by a **length-only GBR (`MAE 13.00` vs `13.76`)**.
- **Closest Papers:**
  - *Partial Input Bias / Spurious Correlations in QE* and *Length Bias in QE Metrics* (recent ACL/EMNLP/arXiv studies documenting that learned QE metrics penalize/reward length and fluent target-only or source-only cues).
  - *CometKiwi* cross-lingual calibration failures noted in *IndicQE-APE* (WMT 2026: `r = -0.21` cross-lingual drift on Indic).
- **Remaining Gap:** Existing IndicQE-APE work has **not** quantified that (1) a length-only baseline beats a fine-tuned 118M multilingual QE model, (2) both MiniLM and XLM-R E7 fail length-matched `(source, mt)` mismatch tests at ~50% chance, and (3) how length-debiased + hierarchical calibration behaves on seen `en-X` vs unseen `X-en` directions.

## Direction C: Token Prediction Instability & Negative Transfer under Sparse Multilingual Supervision
- **Exact Problem:** Token head polarity flips across random seeds (`s43 vs s44` `r = -0.14`) under 2-epoch MiniLM-L12 training with Focal loss and sparse `wtag`.
- **Closest Papers:**
  - *Adapting Auxiliary Losses Using Gradient Similarity* (Du et al., 2018) & *ForkMerge* (Jiang et al., NeurIPS 2023) — negative transfer in auxiliary-task learning.
- **Novelty Risk:** Moderate-to-High. Explaining seed instability on an under-trained 2-epoch 118M model is primarily a **diagnostic/empirical** observation unless shown on converged strong backbones (XLM-R / InfoXLM) as well.
