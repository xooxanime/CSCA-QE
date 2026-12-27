# Phase 2: Research Opportunity Ranking & Novelty Decision

| Rank | Direction | Decision | Methodological Novelty | Empirical Evidence Strength | Reviewer Rejection Risk |
|---:|---|---|---|---|---|
| **1** | **B: Shortcut Learning, Length Confounding & Hierarchical Calibration in Indic MTQE** | **MODIFY / GO (Diagnostic + Debiased Calibration Track)** | Low–Moderate (standard hierarchical/length-debiased calibration, *not* a new neural architecture) | **STRONGEST** (`C4` length-only GBR beats MiniLM `13.00 vs 13.76`; MiniLM `PairAcc=0.406` & XLM-R E7 `PairAcc=0.492` on length-matched mismatch!) | Moderate if framed as "new architecture"; **Low** if framed honestly as an **empirical diagnostic & debiased calibration paper** (or paired with contrastive length-matched negative training). |
| **2** | **A: Missing-Label-Aware Multitask QE (`R1–R8` + MNAR analysis)** | **MODIFY (Only as prerequisite for fixing `R1–R8` on GPU)** | Low (masking missing labels + fixing gradient flow is an engineering fix, not novel ML) | Moderate (MNAR bias `p < 1e-100` verified in `raw_train`, but `R1–R8` not yet retrained) | **High** if submitted as "missing-label masking". |
| **3** | **C: Token Prediction Instability under Sparse Supervision** | **NO-GO (Standalone)** | Low | Strongest evidence is on under-trained 2-epoch MiniLM (`AUROC 0.52–0.61`) | **High** (reviewers will say: "train longer on a real GPU with XLM-R/InfoXLM"). |

---

## Primary Recommended Research Direction
**Direction B — *Shortcut Learning, Length Confounding, and Language-Conditioned Calibration in Low-Resource Indic MTQE* (with optional contrastive length-matched debiasing).**

Why:
1. It is backed by **the most striking, model-independent empirical evidence** in the entire project:
   - Source+target length alone (`C4_len_only_gbr`, `MAE=13.00, r=0.420`) outperforms the 118M MiniLM-L12 QE model (`MAE=13.76, r=0.352`).
   - Both MiniLM-L12 (`PairAcc = 0.406`) and XLM-R-Base E7 (`PairAcc = 0.492`) fail at chance level to distinguish true translations from **length-matched mismatched translations**!
2. It directly addresses why IndicQE-APE models struggle on `axis_a4` and unseen `X-en` directions without relying on broken token-head heuristics.
