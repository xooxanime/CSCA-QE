# Top Five Architecture Candidates

1. **Rank 1 (`8.10`) — D1 (`CF-QE`): Counterfactual Fluency-Adequacy Residual Factorization**
   - *Why*: Directly attacks our empirically verified smoking-gun bottleneck (`Target-Only r = 0.3864 > Original r = 0.2653`) by architecturally orthogonalizing the joint `(src, mt)` representation against the model's own target-only fluency representation `('', mt)` and enforcing a source-foil counterfactual margin.
2. **Rank 2 (`7.85`) — D4 (`EditSev-QE`): Post-Edit-Derived Continuous Severity Aggregation**
   - *Why*: Directly resolves the verified `r(DA, bad_ratio) = -0.133` mismatch in `IndicQE-APE` by deriving continuous token severity from `(mt, post_edit, wtag)` without needing MQM spans.
3. **Rank 3 (`7.58`) — D10 (`Anchor-QE`): Direction-Normalized Anchor-Relative Quality**
   - *Why*: Directly addresses the 25–40 point `ne-en`/`si-en` offset without target labels by scoring relative to a direction-matched anchor, though it requires generating/obtaining anchor translations.
4. **Rank 4 (`6.70`) — D2 (`AsymCov-QE`): Asymmetric Source-Coverage & Hallucination Bottleneck**
   - *Why*: Clean geometric formulation, but heavily overlaps *OTTAWA (ACL 2024 Findings)*.
5. **Rank 5 (`6.65`) — D5 (`CondErr-QE`): Context-Conditioned Token Importance Gate**
   - *Why*: Useful token-weighting mechanism, but less principled than post-edit-derived severity (`D4`).
