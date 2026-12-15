# Research Gap Analysis: Multilingual Indic Quality Estimation

## 1. Executive Summary
Despite recent advancements in neural Machine Translation Quality Estimation (QE), current evaluation architectures face structural limitations when applied to typologically rich and resource-constrained Indic language pairs. This document formally outlines five persistent research gaps identified from the literature, the IndicQE-APE benchmark empirical findings, and foundational neural modeling constraints.

---

## 2. Identified Research Gaps

### Research Gap 1: Cross-Signal Disconnect and Conflict
- **The Problem:** Current QE architectures either predict holistic sentence scores in isolation (e.g., COMETKiwi) or predict both sentence scores and token error spans via parallel feed-forward heads (e.g., xCOMET) without enforcing mutual consistency.
- **Empirical Evidence in IndicQE-APE:** Kanojia et al. (2026) discovered that in 1,320 challenge instances (`axis_a4`), sentence-level direct assessments directly contradict token-level evidence. Standard multitask models can predict a near-perfect sentence score ($DA > 90$) while simultaneously tagging multiple contiguous tokens as `BAD`, or vice-versa.
- **Root Cause:** Standard multi-task loss functions simply sum the regression and token classification losses ($\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{reg}} + \lambda_2 \mathcal{L}_{\text{tok}}$) with no cross-coupling term. The representations are shared only implicitly in the encoder backbone, leaving the prediction heads free to generate mutually contradictory outputs.
- **The Gap to Bridge:** A mathematically principled, differentiable cross-signal consistency objective that explicitly penalizes divergence between predicted token error densities and predicted sentence-level quality.

---

### Research Gap 2: Cross-Lingual Calibration Failure
- **The Problem:** Neural QE models exhibit severe inter-language calibration drift. While a model may rank translations within Hindi accurately, its scores are not directly comparable to Marathi or Tamil translations.
- **Empirical Evidence in IndicQE-APE:** In Table 8 of Kanojia et al. (2026), `CometKiwi-XL` achieves the highest within-language Pearson correlation ($r = 0.680$), but exhibits an alarming negative cross-lingual correlation ($r = -0.21$). High within-language ranking capability is accompanied by severe cross-lingual scale divergence.
- **Root Cause:** Direct assessment annotations vary widely in baseline expectations across language annotator pools. Regressors trained with standard MSE or Smooth L1 overfit to language-specific mean offsets, failing to establish a universally calibrated cross-lingual scale.
- **The Gap to Bridge:** Pairwise ranking constraints constructed within and balanced across language pairs to enforce invariant ordering dynamics independent of baseline language offsets.

---

### Research Gap 3: Gradient Interference in Multitask Indic QE
- **The Problem:** In low-resource Indic languages, sharing encoder representations across sentence quality and token error detection frequently suffers from negative transfer (gradient conflict).
- **Empirical Evidence:** In low-resource Dravidian pairs (`en-ta`, `en-ml`), vocabulary tokenization fragmentation (high subword split ratio) makes token-level error boundaries noisy. Naive joint training can degrade sentence-level Pearson correlation compared to a dedicated regression model.
- **The Gap to Bridge:** Layer-separated projections and adaptive loss weighting that allow the encoder to capture shared semantic-syntactic features while insulating the sentence regression representation from token-level boundary noise.

---

### Research Gap 4: Lack of Calibrated Uncertainty in Neural QE
- **The Problem:** Most neural QE models produce point predictions without an associated measure of predictive uncertainty. In high-stakes translation contexts, knowing *how confident* the model is in its quality assessment is as critical as the score itself.
- **Empirical Evidence:** Annotator disagreement (`axis_a1`) in the IndicQE-APE benchmark affects over 30% of test instances. A single scalar score hides whether an intermediate score (e.g., 50/100) reflects a mediocre translation or a controversial translation with high annotator variance.
- **The Gap to Bridge:** Formulating heteroscedastic regression and Monte Carlo uncertainty estimation that directly correlate with human annotator variance (`da_std`) and provide well-calibrated confidence intervals.

---

### Research Gap 5: The Compute and Deployment Paradox
- **The Problem:** State-of-the-art QE approaches (e.g., xCOMET-XXL, CometKiwi-XL, aya-expanse-32B, GPT-5.5) require massive parameter counts ($\ge 3.5\text{B}$ up to hundreds of billions) and substantial GPU memory clusters. This makes them impractical for real-time translation routing and edge deployment in Indic language ecosystems.
- **The Gap to Bridge:** Demonstrating that a moderately sized, highly optimized multilingual encoder (e.g., XLM-RoBERTa base / InfoXLM base) equipped with principled architectural regularization (CSCA-QE) can achieve competitive or superior correlation compared to massive zero-shot models while remaining fully reproducible and deployable.

