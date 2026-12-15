# 12 Architectural Research Directions & Gap Definitions

Below are 12 distinct architectural directions grounded in our `missing_capability_analysis.md`. Each specifies its missing capability, Mermaid flow, mathematical mechanism, and 8-part research gap.

---

### D1: Counterfactual Fluency-Adequacy Residual Factorization (**CF-QE**)
- **Missing Capability**: Cannot distinguish target-side monolingual plausibility (`Target-Only r=0.3864`) from source-grounded semantic adequacy (`Original r=0.2653`).
- **Diagram**:
```mermaid
flowchart LR
  SRC["Source + MT"] --> ENC["Shared Encoder"]
  MT["Target-Only ('', MT)"] --> ENC
  ENC --> ZA["Joint Rep z_src_mt"]
  ENC --> ZF["Fluency Rep z_mt"]
  ZA --> DIFF["Causal Residual: z_adeq = z_src_mt - P(z_mt)"]
  DIFF --> HEAD["Adequacy Regressor"]
```
- **Math**: $\mathbf{z}_{\text{adeq}} = \mathbf{z}(\text{src}, \text{mt}) - \mathbf{W}_f \mathbf{z}(\emptyset, \text{mt})$, trained with a counterfactual source-foil margin $\mathcal{L}_{\text{cf}} = \max(0, \delta - (\hat{y}(\text{src}, \text{mt}) - \hat{y}(\text{src}_{\text{foil}}, \text{mt})))$.
- **Gap**: *Existing*: Concatenated `[src; mt]` encoders + contrastive negatives (*ACL 2022*). *Missing*: Explicit architectural subtraction/orthogonalization against the model's own target-only fluency pathway. *Falsification*: Fails if `Target-Only` correlation remains high or `ne-en`/`si-en` ranking fails to improve.

### D2: Asymmetric Source-Coverage & Target-Hallucination Dual Bottleneck (**AsymCov-QE**)
- **Missing Capability**: Mean/attention pooling loses asymmetric omission (source token unaligned) vs. hallucination (target token unaligned).
- **Math**: Compute soft Sinkhorn/cosine transport matrix $\mathbf{T} \in \mathbb{R}^{L_s \times L_t}$ between source and MT token states; extract source coverage deficit $\mathbf{c}_s = 1 - \max_t \mathbf{T}_{s,t}$ and target ungroundedness $\mathbf{c}_t = 1 - \max_s \mathbf{T}_{s,t}$.
- **Gap**: Collides closely with *OTTAWA (ACL 2024 Findings)*; only distinct if used as a differentiable bottleneck for sentence DA regression.

### D3: Adversarial Language-Direction Invariant Subspace (**AdvDir-QE**)
- **Missing Capability**: `Z_ev` encodes `90.08%` linear separability for `en-X` vs `X-en`.
- **Math**: Gradient Reversal Layer $\mathcal{L}_{\text{adv}} = -\lambda \text{CE}(g(\text{GRL}(\mathbf{z})), \ell_{\text{dir}})$.
- **Gap**: Standard DANN/GRL; high risk of erasing genuine cross-direction quality cues (as C2 proved!).

### D4: Hierarchical Edit-Severity Aggregation (**EditSev-QE**)
- **Missing Capability**: Binary `OK/BAD` density has `r = -0.133` with DA.
- **Math**: Predict token-level continuous severity $s_t \in [0, 1]$ (supervised by semantic edit distance between `mt` and `post_edit`) and aggregate $\hat{y} = 100 \cdot \sigma(b - \sum_t \alpha_t s_t)$.
- **Gap**: *Existing*: `xCOMET` uses human MQM severity. *Missing*: Deriving continuous severity from `(mt, post_edit, wtag)` without MQM spans. *Falsification*: Fails if derived severity correlates $< 0.25$ with `da_mean`.

### D5: Context-Conditioned Token Importance Gate (**CondErr-QE**)
- **Math**: Token error impact $e_t = p(\text{BAD}_t) \cdot \text{Importance}(\mathbf{h}_t \mid \mathbf{H}_{\text{src}})$.
- **Gap**: Incremental attention-gated variant of `D4`.

### D6: Decomposed Aleatoric-Epistemic Reliability Head (**RelDecomp-QE**)
- **Math**: Evidential / ensemble variance decomposition.
- **Gap**: Collides directly with *Zerva et al. (EMNLP 2022)* and *Zerva & Martins (TACL 2024)*.

### D7: Dynamic Dual-Pathway Evidence Routing (**Route-QE**)
- **Math**: Gumbel-Softmax routing between a *lexical/entity matching* pathway and a *discourse/fluency* pathway.
- **Gap**: Overlaps with MoE adapters (*EMNLP Findings*); hard to justify with 2,400 training rows.

### D8: Cross-Lingual Structural Graph Correspondence (**Graph-QE**)
- **Math**: Bipartite GNN over source-target dependency/subword nodes.
- **Gap**: High complexity; MiniLM lacks dependency parses for low-resource Indic languages.

### D9: Local-Global Disagreement Abstention (**Disagree-QE**)
- **Math**: Predict abstention gate when token-inferred quality diverges from sentence head beyond threshold $\tau$.
- **Gap**: Fails when ground-truth `r(DA, bad_ratio) = -0.133` means disagreement is the *norm*, not an anomaly!

### D10: Direction-Normalized Anchor-Relative Quality (**Anchor-QE**)
- **Math**: Express quality relative to an unlabeled direction-matched pseudo-reference / back-translation anchor $\Delta(\mathbf{z}(\text{src}, \text{mt}), \mathbf{z}(\text{src}, \text{mt}_{\text{anchor}}))$.
- **Gap**: *Existing*: Reference-free encoders score `(src, mt)` in isolation. *Missing*: Self-anchored quality relative to a cheap NMT/round-trip baseline in the same direction, canceling direction-level offset! *Falsification*: Fails if anchor quality varies wildly across `X-en` directions.

### D11: Evidence-Sufficiency Selective Prediction (**Abstain-QE**)
- **Math**: Separate prediction head + learnable abstention cost $\mathcal{L}_{\text{sel}}$ (*Geifman & El-Yaniv*).
- **Gap**: Standard selective prediction; requires informative uncertainty first.

### D12: Multi-Scale Residual Pyramid Pooling (**Pyramid-QE**)
- **Math**: Pool n-gram/phrase-level convolutions + sentence pooling without collapsing token variance.
- **Gap**: Incremental pooling engineering; does not solve fluency shortcut or `X-en` shift.
