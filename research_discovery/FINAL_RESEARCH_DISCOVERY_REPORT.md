# FINAL RESEARCH DISCOVERY REPORT (DEVIL MODE)

> **Core Principle**: *"I would rather abandon six months of work than publish a paper claiming novelty that does not exist."*  
> Every conclusion below is grounded in verified repository artifacts, direct dataset measurements, and web-verified literature in [literature_database.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/literature_database.csv).

---

## 1. The 10 Most Important Unsolved Problems in Multilingual MT QE
1. **Zero-shot cross-direction calibration (`en-X` → `X-en`)**: Unseen reverse directions suffer 25–40 point DA distribution shifts (`ne-en` mean `36.4` vs `train` `76.1`), destroying pooled correlation.
2. **Monolingual target-fluency / partial-input bias** (`Behnke et al., 2022`): Neural QE models score fluent hallucinations/mistranslations too highly when cross-lingual alignment is weak.
3. **Mismatch between binary `OK/BAD` token tags and sentence DA**: In `IndicQE-APE`, `r(da_mean, bad_ratio) = -0.133` in train and `-0.039` in `en-ta`. Binary tags conflate minor morphology with critical errors.
4. **Distribution-free uncertainty under cross-lingual shift** (`Zerva & Martins, TACL 2024`): Split conformal prediction assumes exchangeability, which breaks when moving from `en-X` to `X-en`.
5. **Efficient critical error localization (hallucinations, negations, entities) without 560M–10B encoders** (`WCED 2024`, `HalOmi 2023`, `xCOMET 2024`).
6. **Subword-level vs. word-level alignment in agglutinative Indic scripts** (`ta`, `ml`, `te`), where subword splitting fragments error spans.
7. **Noisy / conflicting human annotations** (e.g., `en-te` has $r = 0.1666$ even for 560M COMETKiwi, and `r = -0.016` to `0.060` for MiniLM).
8. **Heterogeneous partial supervision**: 60% of `IndicQE-APE` train rows lack joint `da_mean + wtag` labels.
9. **Threshold-artifact evaluation**: High calibrated `BAD-F1` (`0.5674` at `th=0.20`) masking near-random `AUROC` (`0.4752`).
10. **Low-resource LLM failure**: Prompting LLMs `<3.4B` parameters fails format and correlation benchmarks (`IndicQE-APE`, `WMT24`).

---

## 2. Limitations Supported by Multiple Independent Papers
- **Fluency / Partial-Input Bias**: Supported by *Behnke et al. (ACL 2022)*, *Contrastive QE (ACL 2022)*, *HalOmi (EMNLP 2023)*, and *WMT24 perturbation tests*.
- **Under-coverage & Subgroup Bias in Standard UQ**: Supported by *Glushkova et al. (EMNLP 2021)* and *Zerva & Martins (TACL 2024)*.
- **Anisotropy & Subspace Misalignment in Multilingual Encoders**: Supported by *Chang et al. (EMNLP 2022)* and *Hämmerl et al. (ACL 2023)*.
- **Token/Span Detection Harder Than Sentence Scoring & Signal Conflict**: Supported by *WMT23 Findings*, *WCED (ACL 2024)*, *xCOMET (TACL 2024)*, and *IndicQE-APE (2024)*.

---

## 3. Genuinely Promising Research Gaps
- **G1**: Unsupervised cross-direction (`en-X` → `X-en`) representation/score calibration without target-direction labels.
- **G2**: Post-edit-derived continuous token severity supervision to fix the `r = -0.133` binary `wtag`-to-DA disconnect.
- **G3**: Source-side counterfactual regularization to break the target-fluency shortcut on unseen `X-en` directions.

---

## 4. The 15 Candidate Contributions & 5. Collision Verdicts
All 15 candidates are detailed in [novelty_candidates.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/novelty_candidates.md) and ranked in [novelty_ranking.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/novelty_ranking.csv):
- **Rejected (Existing Contribution)**: `C14` (Ordinal + Isotonic Calibration), `C13` (Back-translation Contrastive Mining — collides with *Contrastive QE 2022* / *DirectQE 2021*).
- **Very Close Existing Contribution (Differentiation Required)**: `C6` (OT Word Alignment — collides with *OTTAWA ACL 2024*), `C4` (Weighted Conformal Prediction — collides with *Zerva & Martins TACL 2024*), `C11` (Integrated-Gradient Attribution — overlaps *xCOMET*).
- **Partial Overlap (Possible Novelty)**: `C2` (8.40), `C1` (8.00), `C3` (7.83), `C7` (7.43), `C8` (6.98), `C5` (6.58), `C10` (5.90), `C15` (5.55), `C9` (5.38).
- **No Close Match Found (Requires Verification)**: `C12` (7.58 — Latent-Variable Multi-Signal Fusion of DA+TER+WTAG+MQM).

---

## 6. Top Five Candidates & 7. Top Three for Experimental Investigation
**Top 5**: (1) `C2` Subspace Mean-Centering & Outlier Whitening (`8.40`), (2) `C1` Post-Edit-Derived Continuous Token Severity (`8.00`), (3) `C3` Causal Source-Necessity Regularization (`7.83`), (4) `C12` Latent-Variable Multi-Signal Fusion (`7.58`), (5) `C7` Unsupervised Test-Time Prior Anchoring (`7.43`).  
**Top 3 for MVE**: **`C2`, `C1`, and `C3`** (full MVE designs in [top_five_analysis.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/top_five_analysis.md)).

---

## 8–10. Originality, Feasibility, and Best Combined Choice
- **Strongest Originality Potential**: `C12` (Latent-Variable Multi-Signal Fusion) and `C1` (Post-Edit-Derived Continuous Token Severity).
- **Strongest Feasibility**: **`C2` (Subspace Mean-Centering & Outlier Whitening)** — requires **0 training epochs** and runs in **<2 minutes** on existing `v22_exp1` checkpoints!
- **Strongest Originality × Significance Combination**: **`C1` (Post-Edit Continuous Token Severity)** paired with **`C2` (Subspace `X-en` Calibration)** — together they directly attack the two empirically verified root causes of CSCA-QE's failure.

---

## 11. Should CSCA-QE Continue With Its Existing Architecture?
**NO — not with its v1/v2.1/v2.2-Exp2 architecture.**
Our failure analysis ([csca_qe_failure_analysis.md](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/csca_qe_failure_analysis.md)) proves that:
1. Unweighted token-density consistency (`L_cons`) is built on a **false premise** (`r(DA, bad_ratio) = -0.133` in train, `-0.039` in `en-ta`).
2. Heteroscedastic NLL (`L_reg`) collapsed `s -> -5.0`, destroyed token AUROC (`0.4807`), and gave uninformative uncertainty (`Unc Spearman = -0.0494`).
3. Stripping those modules (`v22_exp1_attn_focal`) immediately raised 3-seed Pooled $r$ from `0.1804`/`0.2200` to **`0.2956 ± 0.0221`**, lowered MAE to **`17.25 ± 0.19`**, and flipped Cross-Lingual $r$ to **`+0.2630`**.

---

## 12. Should We Fundamentally Change the Research Methodology?
**YES.** Stop adding speculative auxiliary heads to a 118M sentence-paraphrase encoder (`MiniLM-L12`) and claiming architectural novelty. Pivot the methodology from *"5-head multitask architecture"* to **problem-driven scientific inquiry** focused on:
1. **Unsupervised Cross-Direction Geometric Calibration (`C2`)**, and
2. **Severity-Weighted Token-to-Sentence Grounding (`C1`)** / **Source-Necessity Regularization (`C3`)**.

---

## 13. Exact Research Question to Pursue
> *"Can unsupervised subspace alignment (mean-centering and outlier-dimension whitening) and post-edit-derived continuous token error severity resolve cross-direction distribution shift (`en-X` → `X-en`) and token-sentence signal conflict in lightweight Indic Quality Estimation?"*

---

## 14. What Would Make a Skeptical Reviewer Reject Our Contribution?
1. Submitting `v22_exp1` alone as a paper: Attention pooling + Focal Loss + balanced sampling is **engineering hygiene**, not novel research, and trails 560M COMETKiwi (`0.2956` vs `0.6698`).
2. Claiming `BAD-F1 = 0.567` when `AUROC = 0.475` (a `th = 0.20` threshold artifact).
3. Claiming universal Indic generalization when `en-te` is `r ≈ 0` and `ne-en` has `MAE = 39.55`.
4. Claiming uncertainty estimation when `Unc Spearman = -0.049`.

---

## 15. Smallest Experiment Capable of Demonstrating Real Value
**MVE-1 (`C2`: Unsupervised Subspace Alignment on `v22_exp1` Checkpoints)**:  
Take the already-trained 3 seeds of `v22_exp1_attn_focal` (42, 43, 44), extract pooled representations on the 2,500-example challenge slice, apply **unlabeled** per-direction mean-centering / outlier-dimension removal (`en-X` vs `X-en`), and measure whether Pooled $r$ jumps from `0.2956` to $\ge 0.34$ and `ne-en`/`si-en` MAE drops by $\ge 5$ points in **under 2 minutes on CPU with zero retraining**.
