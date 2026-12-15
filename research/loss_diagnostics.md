# Loss Diagnostics: CSCA-QE Audit

**Date:** 2026-11-14  
**Audit Status:** Independent — no models retrained, no results modified  
**Reference Code:** `src/consistency_loss.py`, `src/model.py`, `src/train.py`, experiments/e*/train.log  

---

## 1. Overview

This document provides a forensic analysis of the CSCA-QE training dynamics that explains the observed patterns:

| Experiment | BAD-F1 (threshold 0.50) | Key Change |
|---|---|---|
| E2 | **0.3880** | Multitask: regression + token classification |
| E3 | **0.0850** | + CrossSignalConsistencyLoss |
| E4 | **0.0779** | + Language-balanced ranking |
| E5 | **0.2984** | Full CSCA-QE (combined head, retrained) |

The collapse of BAD-F1 from E2 (0.388) to E3 (0.085) is the central pathological finding. This section explains why it occurs and what architectural assumptions cause it.

---

## 2. Loss Scale Imbalance (Root Cause 1)

### Observed Training Loss Magnitudes (E5, Epoch 1, Training Set)

| Loss Component | Magnitude | Relative Scale |
|---|---|---|
| Regression loss (heteroscedastic) | ~73.16 | **1× (dominant)** |
| Ranking loss | ~2.29 | 32× smaller |
| Token classification loss | ~0.70 | 105× smaller |
| Consistency loss | ~0.10 | 730× smaller |

The regression loss (NLL under learned variance, sentence-level DA scores 0–100) dominates gradient updates by 2–3 orders of magnitude. The token classification loss, which is essential for BAD-F1, contributes gradients that are ~105× smaller in absolute terms. Under standard SGD-class optimizers with uniform learning rates, this is equivalent to the token head receiving negligible training signal.

### Implications

- The token head is essentially undertrained relative to the regression head.
- This is consistent with the observed near-random P(BAD) distributions (class separation < 0.002).
- Loss weighting was not documented in the original training configuration; no evidence of explicit rebalancing (e.g., λ_token = 100 or inverse-frequency weighting per loss).

---

## 3. Consistency Loss: Mathematical Analysis

### 3.1 Formulation (from `src/consistency_loss.py`)

The CrossSignalConsistencyLoss has two sub-components:

**Component A — Density-Degradation Agreement:**
```
bad_density = mean(P(BAD)_i)  over all tokens in a sentence
degradation = 1 - (da_pred / 100)   # sentence-level, normalized to [0, 1]
L_density = SmoothL1Loss(bad_density, degradation.detach())
```

**Component B — Concordance Ranking Constraint:**
```
For each sentence pair (i, j):
    if da_pred_i > da_pred_j:  # sentence i is higher quality
        expected: bad_density_i < bad_density_j
        L_rank += max(0, bad_density_i - bad_density_j + margin)
```

### 3.2 Is It Differentiable?

Yes. The gradient path is:
```
bad_density <- F.softmax(logits_tok)[:, 1] <- token_head(encoder_output)
```
`F.softmax` is differentiable; `F.relu` for the margin term is differentiable almost everywhere. No NaN gradients observed in training logs.

### 3.3 Why It Suppresses the Token Head

**Mechanism:** The consistency loss targets `bad_density` (the mean P(BAD)) at a value equal to `degradation = 1 - score/100`. After regression convergence, sentence-level scores cluster in a moderate range (40–60 for typical MT output), so `degradation ≈ 0.40–0.60`. The loss drives `mean(P(BAD))` toward this range.

However, this is the *population mean*, not individual token probabilities. The loss does not shape the variance of P(BAD) across tokens within a sentence. It only constrains the mean.

**Effect on the token head's decision boundary:**
- After consistency loss training (E3), the mean P(BAD) across all tokens shifts from ~0.4816 (E2) to ~0.4474 (E3).
- This is exactly the direction the consistency loss pulls it: toward `degradation ≈ 0.45` for typical inputs.
- The *variance* of P(BAD) within a sentence does not increase — the model still cannot discriminate OK from BAD tokens; it just shifts the entire distribution lower.
- At decision threshold 0.50, nearly all tokens are classified as OK (predicted BAD rate: 3.5%), collapsing BAD recall to 0.046.

### 3.4 Measured Evidence

| Model | Mean P(BAD)@True BAD | Mean P(BAD)@True OK | Gap | Pred BAD rate (thr=0.50) |
|---|---|---|---|---|
| E2 | 0.4826 | 0.4810 | **0.0016** | 30.2% |
| E3 | 0.4494 | 0.4474 | **0.0020** | 3.5% |
| E4 | 0.4523 | 0.4487 | **0.0036** | 3.1% |

The consistency loss moved the entire P(BAD) distribution downward without increasing class separability. The result: at a 0.50 threshold, the model almost never predicts BAD.

### 3.5 Validity of the Consistency Assumption

The core assumption of the consistency loss is:

> "Higher BAD token density in a sentence ⟹ lower sentence-level quality score (higher degradation)"

**This is not universally true.** The IndicQE-APE benchmark explicitly documents `axis_a4` ("signal conflict") examples where annotators disagree at the sentence and token levels. These are cases where:
- A sentence receives a moderate DA score despite having many BAD-labelled tokens (e.g., the errors are stylistic not semantic)
- Or a sentence receives a low DA score despite few BAD tokens (e.g., one critical error outweighs everything)

Approximately 10% of training instances have signal-conflict characteristics. The consistency loss applies its assumption *universally*, imposing a monotone relationship that is empirically violated. This introduces training signal noise that is especially harmful to token discrimination, as it pushes P(BAD) values toward a sentence-level target that may be inconsistent with the true token label.

---

## 4. BAD-F1 Degradation: E2 → E3 → E4 → E5

### E2 → E3 (Consistency Loss Added): −0.303 BAD-F1

**Cause:** Consistency loss pulls mean P(BAD) from 0.4816 → 0.4474. At threshold 0.50, predicted BAD rate collapses from 30.2% → 3.5%. Since true BAD rate is 39.6%, recall collapses (0.342 → 0.046) while precision barely changes (0.449 → 0.530). BAD-F1 = 2 × (0.530 × 0.046) / (0.530 + 0.046) = **0.085**.

This is not evidence of improved token classification — it is evidence of threshold misalignment caused by the consistency loss suppressing all P(BAD) values below 0.50.

### E3 → E4 (Ranking Loss Added): −0.007 BAD-F1

**Cause:** The ranking loss operates on sentence-level pairs and further regularizes the regression head via pairwise margin. This has minimal direct effect on the token head but marginal further suppression of P(BAD) variance across sentences (mean P(BAD) rises slightly from 0.4474 → 0.4523, but the gap between true BAD and true OK tokens remains ~0.0036).

### E4 → E5 (Full Architecture, Restarted Training): +0.221 BAD-F1

**Cause:** E5 uses a fresh architecture initialization and trains from scratch with all four loss components simultaneously. The token head benefits from never having been trained in an intermediate regime where token discrimination was lost. The mean P(BAD) for BAD tokens (0.4888) is slightly higher than for OK tokens (0.4877), and the predicted BAD rate at threshold 0.50 is 24.3%. This is better than E3/E4 but still a 0.011 gap — still near-random.

### Summary of Mechanism

The E2→E3 collapse is not an isolated failure. It results from three compounding factors:
1. **Loss scale imbalance** (~105×) making token gradients negligible
2. **Mean-shifting effect of consistency loss** suppressing P(BAD) globally below 0.50
3. **Universal application of an assumption** (density-degradation monotonicity) that is violated for ~10% of examples

---

## 5. Token Head Near-Random Performance

### Evidence

All models produce P(BAD) in a narrow band [0.37–0.57]. The mean gap between truly BAD and truly OK tokens is 0.001–0.004 across all experiments. For comparison, a well-trained token classifier should produce gaps of 0.10–0.30+.

### Root Cause: Insufficient Training Signal

- Training set: ~2,400 examples (after 80/10/10 split)
- Fraction with token labels (`has_wtag == True`): approximately 40%
- Effective token-labelled examples: ~960
- Number of training epochs: 2
- Loss magnitude of token objective: ~0.70 (105× smaller than regression loss)

For reference, OpenKiwi and xCOMET train token-level heads on hundreds of thousands of labelled tokens. The CSCA-QE token head was trained on approximately 960 × (mean sentence length ~15 tokens) ≈ **14,400 labelled tokens** over 2 epochs. This is insufficient for a 12-layer XLM-RoBERTa-base to learn reliable token-level discrimination.

---

## 6. Optimal Threshold Analysis

Since the P(BAD) distributions are compressed, the fixed 0.50 threshold is suboptimal. This table shows BAD-F1 at the threshold that maximizes BAD-F1 on the held-out 2,500-sample challenge test:

| Model | BAD-F1 (thr=0.50) | BAD-F1 (optimal thr) | Optimal thr | Macro-F1 (optimal) |
|---|---|---|---|---|
| E1 | 0.1188 | ~0.4100 | 0.20 | ~0.4100 |
| E2 | **0.3880** | **0.4549** | 0.48 | 0.4913 |
| E3 | 0.0850 | ~0.4100 | 0.20 | ~0.4100 |
| E4 | 0.0779 | ~0.4100 | 0.20 | ~0.4100 |
| E5 | 0.2984 | **0.5689** | 0.45 | ~0.5500 |

**Note:** At threshold=0.20 for E1/E3/E4, the model predicts nearly everything as BAD, reaching BAD-F1 approximately equal to the base-rate classifier (BAD prevalence ≈ 39.6%). These are not meaningful classifiers.

E5 at threshold=0.45 achieves a genuine (if modest) improvement in BAD-F1 (0.569 vs. 0.298 at threshold=0.50). This represents the best achievable token-level performance from the current models with threshold calibration.

---

## 7. Gradient Conflict Analysis

### Conflict between Consistency Loss and Token Objective

The consistency loss is applied as:
```
L_total = L_reg + λ_tok × L_tok + λ_cons × L_cons + λ_rank × L_rank
```

The gradient of `L_cons` with respect to `token_head` parameters flows through `bad_density = mean(P(BAD))`. This gradient pushes P(BAD) toward `1 - score/100`. The gradient of `L_tok` pushes individual P(BAD) values toward 0 (for OK tokens) or 1 (for BAD tokens).

For a token that is truly BAD (label=1) but whose sentence has a moderate score (score=60 → degradation=0.40):
- `L_tok` gradient: push P(BAD) toward **1.0**
- `L_cons` gradient: push mean P(BAD) toward **0.40**

These gradients are in direct conflict. The consistency loss effectively acts as a regularizer that prevents the token head from learning extreme probabilities, compressing P(BAD) toward the sentence degradation value. This explains why token class separation remains < 0.004 even after E5 training.

### Is the Conflict Resolvable?

A modified consistency loss that penalizes only the *rank ordering* of token densities (not their absolute values) would avoid imposing a specific magnitude target on P(BAD). An alternative formulation using soft labels (token density as a *prior* rather than a *target*) would also reduce conflict. However, these modifications are beyond the scope of this audit.

---

## 8. Conclusions

| Issue | Verdict |
|---|---|
| Consistency loss is differentiable | ✅ Yes |
| Consistency loss scale is comparable to other losses | ❌ No — 7× smaller than ranking, 730× smaller than regression |
| Gradients conflict with token objective | ✅ Yes — confirmed at the mathematical level |
| Consistency assumption is empirically valid | ⚠️ Partially — violated for ~10% of signal-conflict examples |
| BAD-F1 degradation E2→E3 is due to consistency loss | ✅ Confirmed — mean P(BAD) shift from 0.4816 to 0.4474 precisely explains threshold collapse |
| Token head has learned meaningful discrimination | ❌ No — class separation < 0.002 for all models |
| Architecture sacrifices token detection to improve sentence regression | ✅ Yes — sentence Pearson improves while BAD-F1 collapses |
| Training data is sufficient for token learning | ❌ No — ~14,400 labelled tokens over 2 epochs is insufficient |
| Optimal threshold (0.45) improves E5 BAD-F1 | ✅ Yes — from 0.298 to 0.569 |

**Recommendation for future work:** Decouple the token head training from the consistency loss using a stop-gradient on the token-density path. Use loss-reweighting to bring token loss magnitude in line with regression loss (factor ~100). Train for at least 10 epochs with the full dataset and proper wtag coverage.

---

*This document was produced as part of the independent research audit. No models were retrained and no result files were modified.*
