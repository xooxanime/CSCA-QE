# Architecture Novelty Assessment: CSCA-QE

**Date:** 2026-11-14  
**Audit Status:** Independent — read-only analysis of architecture code and prior literature  
**Scope:** Determine what in CSCA-QE is genuinely novel versus adapted from prior work  

---

## 1. Summary Table

| Component | Prior Work | CSCA-QE Adaptation | Genuinely Novel? |
|---|---|---|---|
| Multilingual pretrained encoder (XLM-RoBERTa) | Shared by COMETKiwi, xCOMET, OpenKiwi | Identical usage | No |
| [CLS]-pooled regression head | COMETKiwi (all variants) | Near-identical | No |
| Multitask sentence + token prediction | xCOMET (token+sentence) | Minor adaptation | No |
| Token-level OK/BAD labeling | OpenKiwi, DeepQuest | Identical formulation | No |
| Pairwise ranking loss (margin-based) | RUSE, DirectQE, existing ranking QE | Minor adaptation | No |
| Heteroscedastic uncertainty regression | Kendall & Gal (2017), applied to QE in several works | Adapted | No |
| Cross-signal consistency loss (density-degradation) | **Not found in reviewed literature** | New formulation for QE | **Partial** |
| Language-balanced stratified pair construction | Standard in multilingual NLP; not specific to QE | QE-specific application | No |
| Combined 4-objective training for Indic QE | Not found in Indic QE specifically | Principled integration | Partial |

---

## 2. Component-by-Component Analysis

### 2.1 Encoder: XLM-RoBERTa-base

**Prior work:** XLM-RoBERTa (Conneau et al., 2020) is used as the encoder backbone by virtually all recent multilingual QE systems, including COMETKiwi (Rei et al., 2022b), xCOMET (Guerreiro et al., 2023), and OpenKiwi (Kepler et al., 2019+).

**CSCA-QE usage:** Identical — a pretrained `xlm-roberta-base` model is loaded from Hugging Face and fine-tuned. No architectural modification to the encoder (no adapter layers, no prefix tuning, no mixture-of-experts).

**Novelty assessment:** None. This is standard practice.

---

### 2.2 Sentence-Level Regression Head

**Prior work:** COMETKiwi (all variants: 22, XL, XXL) uses a linear layer on the [CLS] token representation to predict a Direct Assessment score. COMET-22 uses a similar structure for reference-based scoring.

**CSCA-QE usage:** `nn.Linear(hidden_size, 1)` on the pooled [CLS] representation. Identical structure to COMETKiwi.

**Novelty assessment:** None.

---

### 2.3 Heteroscedastic Uncertainty Regression

**Prior work:** Heteroscedastic regression (predicting mean and log-variance simultaneously, trained with NLL loss) was introduced to deep learning by Kendall & Gal (2017) and applied to NLP uncertainty estimation in multiple works. Applied to MT quality estimation in Zerva et al. (2021) and later works. The specific formulation `output = (μ, log σ²); loss = 0.5 × (y - μ)² / exp(log σ²) + 0.5 × log σ²` is standard.

**CSCA-QE usage:** An `nn.Linear(hidden_size, 2)` output head producing `(da_pred, log_var)` with standard NLL loss. This is a direct application of the established technique.

**Novelty assessment:** None. This is a well-known technique applied in an established way.

---

### 2.4 Multitask Token + Sentence Prediction

**Prior work:** xCOMET (Guerreiro et al., 2023) is the most direct predecessor: it uses a shared XLM-RoBERTa encoder with separate heads for sentence-level (reference-based and reference-free) and token-level (source and target spans) prediction, trained jointly. OpenKiwi also uses multitask sentence + token prediction but with different architectures (predictor-estimator).

**CSCA-QE usage:** Shared encoder with a sentence regression head (on [CLS]) and a token classification head (on each token's representation). Loss is a weighted sum: `L = L_reg + λ_tok × L_tok`.

**Novelty assessment:** Minimal. This is a subset of what xCOMET does. The specific choice of `λ_tok` weighting and the absence of source-side token annotations are CSCA-QE's particular configuration, not a novel architecture.

---

### 2.5 Token-Level OK/BAD Classification

**Prior work:** OpenKiwi (Kepler et al., 2019 and later versions) is the canonical system for token-level OK/BAD prediction. DeepQuest (Ive et al., 2018), TransQuest (Ranasinghe et al., 2020), and xCOMET all implement token-level error detection. The standard formulation (binary cross-entropy on each target token, with positive class weighting for BAD) is used in all these systems.

**CSCA-QE usage:** Standard `nn.Linear(hidden_size, 2)` token classification head with `F.cross_entropy(..., weight=[1.0, pos_weight])`. Identical to OpenKiwi's basic formulation.

**Novelty assessment:** None.

---

### 2.6 Pairwise Ranking Loss

**Prior work:** Pairwise ranking losses for QE have been explored in DirectQE (Fomicheva et al., 2020), RUSE (Shimanaka et al., 2018), and several other works. The standard formulation uses a margin loss: `max(0, margin - (score_better - score_worse))` over pairs ranked by human DA scores. BLEURT also uses a listwise variant.

**CSCA-QE language-balanced variant:**
```python
# Stratified pair construction: pairs drawn from the same language pair
# Margin: max(0, 0.1 - (da_pred_i - da_pred_j))  where da_true_i > da_true_j
```

**Novelty assessment:** Minimal. The specific contribution is sampling pairs *within* language pairs (to avoid cross-lingual score scale confounds) rather than globally. This is a sensible engineering choice but not a novel algorithmic contribution — stratified sampling is standard in multilingual NLP.

---

### 2.7 Cross-Signal Consistency Loss (Most Novel Component)

**Prior work:** No exact prior formulation was found in the reviewed literature. Related concepts exist:
- **Multi-task consistency regularization** (general ML): penalty for inconsistent predictions across heads (Ruder, 2017; survey)
- **DA score–error correlation**: studied in several QE papers but not enforced as a training loss
- **Rank consistency between sentence and word level**: mentioned descriptively in xCOMET paper but not implemented as a loss

**CSCA-QE formulation:**
```
L_cons = λ1 × SmoothL1(mean(P(BAD)), 1 - da_pred/100)  
       + λ2 × Σ max(0, density_i - density_j + margin) for pairs where da_pred_i > da_pred_j
```

This is a *differentiable soft constraint* that explicitly enforces a numerical relationship between the token-level output (mean P(BAD) density) and the sentence-level output (normalized regression score). The formulation is specific to the QE setting and was not found in this exact form in prior work.

**Caveats on novelty:**
1. The idea of enforcing consistency between task heads is well-known in multi-task learning.
2. The specific density-degradation relationship is a modeling assumption that is not always empirically valid (see `research/loss_diagnostics.md`, Section 3.5).
3. As documented in the loss diagnostics, the loss in practice *hurts* token classification due to gradient conflict.

**Novelty assessment:** Partial — the specific differentiable formulation is new to the best of the auditor's knowledge, but the underlying concept is not, and the formulation is empirically counterproductive.

---

### 2.8 Full 4-Objective Combined Training

**Prior work:** Systems with 3+ training objectives exist (xCOMET, OpenKiwi v2), but their specific combination of regression + token + consistency + ranking on the IndicQE-APE benchmark is not in the literature.

**CSCA-QE contribution:** Adapting and combining these four objectives specifically for the Indic multilingual QE setting, motivated by specific failure modes documented in the benchmark (poor cross-lingual generalization, sentence-token inconsistency, calibration issues).

**Novelty assessment:** Partial. The integration is principled and motivated, but each component is adapted from prior work. The combination itself, applied to Indic QE, constitutes an engineering contribution rather than a theoretical one.

---

## 3. Comparison to Most Similar Systems

### 3.1 vs. COMETKiwi (Rei et al., 2022b)

| Dimension | COMETKiwi | CSCA-QE |
|---|---|---|
| Encoder | XLM-RoBERTa-large | XLM-RoBERTa-base |
| Sentence head | Linear on [CLS] | Linear on [CLS] |
| Token head | None in core model | Yes (OK/BAD per token) |
| Uncertainty | No | Yes (heteroscedastic) |
| Consistency loss | No | Yes |
| Ranking loss | No | Yes |
| Training data | WMT QE datasets | IndicQE-APE subset |

CSCA-QE adds token prediction, uncertainty, consistency, and ranking to what is otherwise a COMETKiwi-class architecture, using a smaller encoder.

### 3.2 vs. xCOMET (Guerreiro et al., 2023)

| Dimension | xCOMET | CSCA-QE |
|---|---|---|
| Encoder | XLM-RoBERTa-XL/XXL | XLM-RoBERTa-base |
| Sentence + Token | ✅ Both | ✅ Both |
| Span detection | ✅ Source + target spans | ❌ Target tokens only |
| Consistency loss | ❌ | ✅ |
| Ranking loss | ❌ | ✅ |
| Uncertainty | ❌ | ✅ |
| Indic language focus | ❌ | ✅ |

CSCA-QE is structurally a simplified xCOMET (smaller encoder, no span detection, target tokens only) with the addition of consistency, ranking, and uncertainty objectives. The simplification is partly forced by computational constraints (CPU-only training).

### 3.3 vs. OpenKiwi (Kepler et al., 2019+)

OpenKiwi uses a predictor-estimator architecture which is more complex but also more data-hungry. CSCA-QE uses a simpler encoder-only approach. The token labeling formulation is shared, but the training objectives and architecture are substantially different.

---

## 4. Verdict

### What is Genuinely Novel
1. **The specific Cross-Signal Consistency Loss formulation** — a differentiable density-degradation agreement loss with concordance ranking constraint applied to QE. Not found in this exact form in prior work.
2. **Application to Indic QE benchmark** — no prior work applies this combination of objectives to the IndicQE-APE benchmark languages.

### What is Adapted from Prior Work
1. XLM-RoBERTa encoder: standard
2. CLS-pooled regression: from COMETKiwi
3. Multitask sentence + token: from xCOMET
4. Token OK/BAD labeling: from OpenKiwi
5. Heteroscedastic uncertainty: from Kendall & Gal (2017)
6. Pairwise ranking loss: from DirectQE / RUSE

### What is Not Supported by Experiments
1. The claim that the consistency loss *improves* token discrimination — it demonstrably does not (BAD-F1 collapses E2→E3).
2. The claim that the architecture is a "fundamentally new" design — it is a principled integration.
3. The claim that CSCA-QE establishes a new state of the art on IndicQE-APE — the comparison is not on identical test examples and the token metrics are threshold-sensitive artifacts.

### Overall Assessment

CSCA-QE is **not a fundamentally new architecture** but represents a **principled, motivated engineering integration** of established components, with one partially novel algorithmic contribution (the cross-signal consistency loss). Its value lies in:
- Investigating the interaction of these objectives in an Indic multilingual setting
- Documenting the specific failure modes of the IndicQE-APE benchmark
- Demonstrating that sentence-level improvements are achievable with modest compute (CPU, 2 epochs, 2,400 examples)

Its limitations are:
- Token classification does not learn meaningful discrimination under current training conditions
- The consistency loss, while novel in formulation, is empirically counterproductive for token detection
- Comparisons to published baselines are on different test sample sizes, limiting direct claims of superiority

---

*This document was produced as part of the independent research audit. No models were retrained and no result files were modified.*
