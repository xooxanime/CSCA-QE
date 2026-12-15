# Architecture Novelty Collision Audit (Section 9)

Each of the 15 candidates is audited against existing literature and classified on the 5-tier Devil Mode scale:
- **1:** Already established
- **2:** A minor modification
- **3:** A new application of an established method
- **4:** A potentially distinct architecture
- **5:** A genuinely unexplored capability based on available evidence

---

## Collision Audit Table

| ID | Candidate | Closest Existing Work / Equivalence | Collision Risk | Tier (1–5) | Hostile Reviewer Critique |
|---|---|---|---|---:|---|
| **C1** | `DSF-QE` (Dual-Scale Factorized QE) | GroupDRO (Sagawa 2020) + INLP/HSIC + Mahalanobis OOD (Lee 2018) | **Medium** | **3–4** | "You combined within-group z-score ranking with a Mahalanobis OOD gate on LP embeddings. Clean, but components exist separately." |
| **C2** | `LCH-QE` (Language-Conditional Hypernetwork) | MAD-X (Pfeiffer 2020), Hypernetworks for NLP | **High** | **2** | "Hypernetwork generating a 2-param affine head is a minor PEFT/adapter variant and underdetermined with 6 `en-X` pairs." |
| **C3** | `CMIB-QE` (Conditional MI Bottleneck) | Conditional DANN / CLUB MI minimization | **High** | **3** | "Replacing marginal adversary with conditional MI estimator `I(Z;G|Y)` is a known domain-adaptation trick." |
| **C4** | `RFAC-QE` (Rank-First Anchor-Calibrated) | Pairwise ranking QE (`E4` / `V21-C`) + isotonic calibration | **Very High** | **1–2** | "Training with ranking loss + post-hoc calibration is standard WMT QE practice." |
| **C5** | `DSS-QE` (Dual-Stream Script-Separated) | Scalar-mix COMET (Rei 2020) + Artetxe et al. (2020) | **Very High** | **2** | "Splitting transformer layers 1–6 vs 7–12 is just constrained scalar mixing." |
| **C6** | `EC-SNGP-QE` (Evidence-Coupled SNGP) | SNGP (Liu et al., NeurIPS 2020) + Zerva et al. (2022) | **High** | **3** | "Applying SNGP to a QE encoder is a direct application of Liu et al. (2020) unless the evidence-coupling is structurally distinct." |
| **C7** | `CG-ConfQE` (Covariate-Continuous Conformal) | Zerva & Martins (TACL 2024) + Gibbs et al. (2025) | **High** | **3** | "Post-hoc localized conformal prediction over QE covariates is an application of Gibbs et al. (2025), not a new neural architecture." |
| **C8** | `SR-MoE-QE` (Selective-Risk MoE) | SelectiveNet (Geifman & El-Yaniv 2019) + Switch MoE | **High** | **2–3** | "Adding an abstention expert to MoE is equivalent to SelectiveNet's selection head." |
| **C9** | `MAE-QE` (Manifold-Anchored Evidential) | Deep Evidential Regression (Amini 2020) + RBF prototypes | **Medium** | **3** | "Anchoring `nu` via RBF prototypes fixes Amini et al. collapse, which is a known fix in OOD evidential learning." |
| **C10** | `EMP-QE` (Error Meta-Predictor) | Kamath et al. (ACL 2020) selective QA calibrator | **Very High** | **1** | "Directly reproduces Kamath et al. (2020) on QE features." |
| **C11** | `BICAS-QE` (Bidirectional Cross-Attention Sufficiency-Gated) | COMETKiwi (Rei 2022) + BERTScore (Zhang 2020) + PVI (Ethayarajh 2022) | **Low–Medium** | **4–5** | "Closest works are BERTScore (no reliability/abstention) and PVI (requires ground-truth `Y`). Combining differentiable bidirectional token-alignment residuals (`omit`, `add`, entropy) into a **test-time evidence-sufficiency gate** that drives conditional reliability and abstention is structurally distinct—*provided* we prove it beats SNGP/Behnke et al.!" |
| **C12** | `APVI-QE` (Amortized PVI) | Ethayarajh et al. (ICML 2022) + Behnke et al. (ACL 2022) | **Medium** | **3** | "KL between `(src, mt)` and `("", mt)` is a 2-pass test-time PVI heuristic with OOD empty-source issues." |
| **C13** | `DG-QE` (Dual-Graph Coverage) | Graph neural MT metrics | **High** | **2–3** | "GNN over dependency trees is established and brittle on low-resource Indic scripts." |
| **C14** | `EIB-SR` (Evidential IB with Sufficiency Routing) | Deep VIB (Alemi 2017) + Amini et al. (2020) | **Low–Medium** | **4** | "Alignment-conditioned KL prior `N(0, sigma_align^2 I)` inside VIB+NIG is mathematically neat, though reviewers may see it as VIB + NIG unless alignment-prior necessity is ablated." |
| **C15** | `CFAN-QE` (Contrastive Foil-Calibrated) | Behnke et al. (ACL 2022) + Xin et al. (ACL 2021) | **Medium–High** | **2–3** | "Extends Behnke et al. (2022) binary foil task to a graded degradation hierarchy—a training objective rather than a new architecture." |

---

## Key Takeaway from the Collision Audit
- **Most candidates (C2, C3, C4, C5, C6, C7, C8, C10, C13, C15)** are **Tiers 1–3**: useful baselines or post-hoc wrappers, **not** architecture-level breakthroughs.
- **Only 3–5 candidates (`C11 BICAS-QE`, `C14 EIB-SR`, `C1 DSF-QE`, plus `C6 EC-SNGP-QE` and `C7 CG-ConfQE` as reliability/conformal companions)** offer a defensible structural distinction—and **`C11 (BICAS-QE)`** is the clearest **Tier 4–5** capability because **no existing QE architecture computes test-time bidirectional alignment sufficiency to drive conditional reliability and abstention**.
