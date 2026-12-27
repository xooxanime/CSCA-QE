# Phase 3: Controlled Training Design (`T0–T6`)

**Implementation:** [training_variants.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/models/training_variants.py), [test_phase3_matching_loss.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/tests/test_phase3_matching_loss.py) (`2/2` unit tests passing).

## 1. Mathematical Formulation & Comparison

- **Proposed Crossed-Pair Objective (`[0, 1]` normalized score space):**
  $$D = Q_{11} + Q_{22} - Q_{12} - Q_{21}, \quad \mathcal{L}_{\text{match}} = \max(0,\, m - D)$$
  $$\mathcal{L}_{\text{total}} = \lambda_{\text{reg}}\mathcal{L}_{\text{reg}} + \lambda_{\text{tok}}\mathcal{L}_{\text{tok}} + \lambda_{\text{match}}\mathcal{L}_{\text{match}}$$
  with $\lambda_{\text{reg}}=20.0, \lambda_{\text{tok}}=2.0, \lambda_{\text{match}}=2.0, m=0.10$ (10 DA points).
- **Difference vs Standard Pairwise Ranking & InfoNCE:**
  - Standard pairwise ranking compares two *different* segments $(S_1, T_1)$ vs $(S_2, T_2)$ by human DA score, which does not penalize source-only or length shortcuts.
  - Contrastive QE (*Huang et al., ACL 2023*) contrasts $(S, T)$ against $(S, T')$, which still allows target-length shortcuts if $T'$ is not length-matched.
  - Length-matched `2×2` `L_match` cancels additive source-only and target-only biases ($f(S) + g(T) \implies D = 0$).
- **Cancellation Failure Mode & Per-Pair Control:** Because $D = (Q_{11} - Q_{12}) + (Q_{22} - Q_{21})$, a large positive margin on pair 1 ($+0.60$) can mask failure on pair 2 ($-0.40$, still giving $D = +0.20 > m$). We therefore include `per_pair_control=True` ($\frac{1}{4}\sum \text{ReLU}(m/2 - \Delta_{ij})$), verified in `test_crossed_pair_cancellation_and_per_pair_control`.

## 2. Controlled Variants (`T0–T6`) & Compute Budget

All variants share identical `train.parquet` (`2,400` rows), `val.parquet` (`3,081` rows), `seed ∈ {42, 43, 44}`, AdamW (`lr=5e-5` enc / `1.5e-4` heads), batch size `32`, `2` epochs:
- `T0`: Original MiniLM Exp1
- `T1`: Corrected multitask (verified masking + word-level metrics)
- `T2`: `T1` + random-negative pairwise ranking
- `T3`: `T1` + length-matched pairwise ranking
- `T4`: `T1` + random-negative `2×2` crossed-pair matching
- `T5`: `T1` + length-matched `2×2` crossed-pair matching
- `T6`: `T1` + length & domain matched `2×2` crossed-pair matching

**Estimated Compute:** `T0/T1` take ~22 min/run on CPU; `T4–T6` require 2× forward/backward passes (`4` combinations per pair), so ~45–55 min/run on CPU (~16–20 hours for 3 seeds × 7 variants on CPU, or ~15–20 minutes total on a single GPU).
