# Novelty Collision Audit — CF-QE (Counterfactual Fluency-Adequacy Residual Factorization)

**Role:** Devil Mode Skeptical ACL/EMNLP/TACL Reviewer  
**Target Hypothesis:** CF-QE (`z_adequacy = z_joint - proj(z_joint, stop_grad(z_target))`) as a novel architectural solution to the target-fluency shortcut in multilingual QE.

---

## 1. Executive Summary of Literature Collisions

Under Devil Mode rules (*assume the idea already exists until proven otherwise*), the core problem and several components of CF-QE **collide substantially with established ACL/EMNLP/WMT literature**:

1. **The Problem ("Target-Fluency Shortcut / Partial Input Bias in QE") is NOT New:**
   - **Behnke, Fomicheva, & Specia (ACL 2022)**, *"Bias Mitigation in Machine Translation Quality Estimation"*, explicitly identified and named **partial input bias** in neural QE: QE models over-rely on target-side monolingual fluency while ignoring source-grounded adequacy, scoring fluent mistranslations too highly. They already tested target-only baselines, counterfactual/augmented semantic divergence tasks, and adversarial gradient-reversal debiasing.
   - **Sun, Wang, & Liu (2020)** and related WMT QE target-only / reference-free analyses demonstrated that target-only fluency signals carry strong correlation on WMT QE datasets, sometimes rivaling weak source-conditioned baselines.
2. **The Mathematical Mechanism (Instance-wise Orthogonal Residual Projection) Collides with INLP / Counterfactual Debiasing:**
   - Removing a spurious/unwanted subspace via orthogonal projection $z_{\perp} = z - \frac{\langle z, u \rangle}{\|u\|^2} u$ is standard linear algebra used in **Iterative Nullspace Projection (INLP; Ravfogel et al., ACL 2020)**, concept erasure (**LEACE; Belrose et al., NeurIPS 2023**), and **counterfactual representation debiasing**.
   - What differs slightly in CF-QE is projecting onto an **instance-specific** counterfactual forward-pass vector $z_{\text{target}} = \text{Encoder}(\emptyset, \text{MT})$ rather than a global learned linear classifier normal $u$ or adversarial gradient-reversal head.
3. **Source-Counterfactual Probing (Shuffled / Wrong Source) Already Exists:**
   - Shuffled-source / adversarial-source sensitivity testing is a standard diagnostic in MT evaluation and QE (e.g., **Sai et al., 2021**; **Behnke et al., ACL 2022**; **Kocmi et al., WMT**), not a novel methodological invention.

---

## 2. Component-by-Component Collision Matrix

| CF-QE Component | Closest Existing Literature | Overlap Severity | Remaining Delta (If Any) |
|---|---|---:|---|
| **Diagnosis: QE models over-rely on target fluency** | Behnke, Fomicheva, & Specia (ACL 2022), *Bias Mitigation in MTQE* ("partial input bias") | **HIGH (Direct Collision)** | Only novel if shown as a *cross-pair pooling / X-en unseen direction* failure mode on low-resource Indic QE—and even then, our own COMETKiwi test shows it does **not** hold for strong pretrained QE models. |
| **Counterfactual target-only baseline $z_{\text{target}}$** | Target-only QE baselines; Behnke et al. (2022) partial-input probes | **HIGH** | Standard diagnostic probe, not a new module. |
| **Adversarial / multi-task removal of target-only bias** | Behnke et al. (2022) gradient-reversal & auxiliary semantic-divergence task | **HIGH** | Behnke et al. already showed auxiliary augmented-data multitask training beats adversarial removal. |
| **Orthogonal residual projection $z_{\text{joint}} - \text{proj}(z_{\text{joint}}, z_{\text{target}})$** | INLP (Ravfogel et al., 2020); orthogonal subspace projection in debiasing | **MEDIUM–HIGH** | Instance-wise counterfactual projection onto $z_{\text{target}}$ (with `stop_grad`) rather than a global concept subspace. |
| **Counterfactual source-foil margin** | Contrastive / margin-based MT evaluation (e.g., contrastive negative source pairs) | **HIGH** | Standard margin ranking loss with negative source sampling. |

---

## 3. Mathematical & Geometric Audit of the Proposed CF-QE Formula

Section 8 proposes:
$$z_{\text{joint}} = \text{Encoder}(\text{source}, \text{MT}), \quad z_{\text{target}} = \text{Encoder}(\emptyset, \text{MT})$$
$$z_{\text{adequacy}} = z_{\text{joint}} - \text{proj}(z_{\text{joint}}, \text{stop\_grad}(z_{\text{target}}))$$

A skeptical reviewer raises **four immediate technical objections**:

1. **Non-Comparable Representation Spaces (Domain Shift Under Empty Source):**
   - When a cross-encoder trained on `[CLS] source [SEP] MT [SEP]` receives `("", MT)`, the `[SEP]` token position, attention-sink distribution, and LayerNorm statistics shift dramatically. As seen in `source_ablation_results.csv`, removing the source shifts `Pred_Mean` by `+5.85` to `+8.10` DA points in MiniLM and collapses COMETKiwi's `Pred_Mean` from `55.79` to `34.26`! Thus $z_{\text{target}}$ is **not** a clean "pure fluency" vector in the same coordinate frame as $z_{\text{joint}}$; it is an out-of-distribution empty-prefix embedding.
2. **Rank-1 Instance Projection Destroys Useful Semantic/Fluency Signal Without Guaranteeing Disentanglement:**
   - Subtracting the scalar projection along a single 384-d or 768-d vector $z_{\text{target}}$ only removes **one 1D direction** per example. Because fluency information is distributed across a multi-dimensional subspace (and correlated with lexical/syntactic embeddings of the MT sentence), a rank-1 projection fails to remove all target-only information while potentially erasing shared lexical-semantic features needed for DA prediction.
3. **Why Subtract Adequacy-Relevant Target Signal?**
   - Human DA quality scores are **not** pure adequacy minus fluency—both fluency and adequacy legitimately contribute to human DA! If an MT output is ungrammatical gibberish, human DA is low regardless of lexical overlap. Completely erasing $z_{\text{target}}$ forces the head to ignore legitimate target-side fluency evidence, unless $z_{\text{target}}$ and $z_{\text{adequacy}}$ are *re-weighted* or *residually combined* ($\hat{y} = f_{\text{flu}}(z_{\text{target}}) + f_{\text{adeq}}(z_{\perp})$).
4. **Simpler Baseline Collision:**
   - Even if one wanted to separate $z_{\text{target}}$ from $z_{\text{joint}}$, a linear residualization across a batch/training set or a simple two-branch gating / Behnke et al. (2022) auxiliary counterfactual-source loss is simpler and avoids OOD empty-source encoding.

---

## 4. Reviewer Verdict on Novelty

- **Is CF-QE genuinely novel at ACL/EMNLP/TACL?** **No, not as currently framed.**
  - The problem ("partial input bias / target-fluency shortcut") was already named and studied by **Behnke, Fomicheva, & Specia (ACL 2022)**.
  - Orthogonal projection for bias/confound removal is standard (**INLP** / subspace projection).
  - Worse, our empirical validation shows that the motivating premise (`Target_Only r > Original r`) **does not even hold** on COMETKiwi (`0.3549` vs `0.6785`) and **reverses within every individual language pair** on MiniLM and E6!

A reviewer would reject a paper claiming CF-QE solves a "general QE target-fluency shortcut" on both **novelty** (Behnke et al. ACL 2022) and **empirical premise** (the pooled correlation gain under `Target_Only` is a cross-pair Simpson's Paradox artifact).
