# BICAS-QE Architecture Specification (Phase B)

**Architecture:** Bidirectional Cross-Attention Sufficiency-Gated Quality Estimation (`BICAS-QE`)  
**Backbone:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`118M`, `d=384`) — zero COMETKiwi/XCOMET weights.

---

## Component-by-Component Specification

### A. Source and Target Span Representations
- Input `[CLS] source [SEP] mt [SEP]` is encoded by the shared Transformer into token states $H \in \mathbb{R}^{L \times d}$.
- Using `sep_token_id` boundaries, $H$ is partitioned into $H_s \in \mathbb{R}^{L_s \times d}$ (source) and $H_t \in \mathbb{R}^{L_t \times d}$ (MT), preserving token-level correspondence without premature `[CLS]`/`mean` collapse.

### B. Bidirectional Cross-Attention Evidence Interaction
- Unlike standard Transformer self-attention (which mixes `src-src`, `mt-mt`, `src-mt`, and `[CLS]` indiscriminately before pooling), `BICAS-QE` computes an explicit **cross-only directional alignment matrix** between $H_s$ and $H_t$:
  - Forward alignment $A_{s \to t} \in [0,1]^{L_s \times L_t}$ (where each source token distributes mass over MT tokens).
  - Backward alignment $A_{t \to s} \in [0,1]^{L_t \times L_s}$ (where each MT token distributes mass over source tokens).
- **Important Caveat:** Bidirectional cross-attention itself is **not** claimed as novel (it is standard in cross-encoders and alignment metrics like BERTScore). Its role here is strictly structural: isolating directional coverage and residual unaligned mass as inputs to the sufficiency representation.

### C. Evidence Sufficiency Representation (Multi-Faceted, Non-Scalar)
Instead of collapsing reliability into one arbitrary scalar, `BICAS-QE` extracts a structured **4-component evidence vector** $e(x)$:
1. **Missing Source Content / Omission Residual ($u_{\text{omit}}$):** Fraction of source content lacking strong MT alignment ($1 - \max_j \cos(H_{s,i}, H_{t,j})$).
2. **Unaligned Target / Addition Residual ($u_{\text{add}}$):** Fraction of MT tokens ungrounded in the source ($1 - \max_i \cos(H_{s,i}, H_{t,j})$).
3. **Ambiguous / Diffuse Alignment Entropy ($H_{\text{align}}$):** Mean normalized Shannon entropy of $A_{s \to t}$ and $A_{t \to s}$, distinguishing *sharp mismatch* from *diffuse/ambiguous alignment* (e.g., unfamiliar script).
4. **Input-Space Familiarity ($d_{\text{LP}}(z)$):** Latent distance to training support (Mahalanobis / RBF distance), separating *unfamiliar linguistic conditions* from *broken source-target correspondence*.

### D. Sufficiency-Gated Quality Prediction
- An evidence sufficiency head maps the normalized evidence vector $e(x)$ (with **fertility normalization** controlling for `src_toks/src_words` and length ratio) to $S(x) \in [0,1]$.
- **Anti-LP-Shortcut Constraint:** $S(x)$ must *not* simply act as a binary `en-X` vs `X-en` language detector; it must be evaluated **within** each language pair and compared against `Mahalanobis LP-OOD`!

### E. Conditional Reliability Estimation
- Distinguishes three sources of error:
  1. **Aleatoric uncertainty** $\hat{\sigma}_{\text{ale}}(x)$ (inherent annotation noise / ambiguous source-MT).
  2. **Epistemic / OOD uncertainty** $\hat{\sigma}_{\text{epi}}(x)$ (unfamiliar direction/script).
  3. **Evidence-insufficiency risk** $1 - S(x)$ (missing or ungrounded alignment evidence).

### F. Selective Prediction / Abstention
- Abstains when conditional reliability drops below threshold $\tau$ (or conformal interval width exceeds risk budget), evaluated via **within-LP `Excess-AURC`** and **within-LP `Unc_Err_Spearman`**, never by abstaining on entire language pairs uniformly.
