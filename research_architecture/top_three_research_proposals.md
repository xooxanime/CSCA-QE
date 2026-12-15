# Top Three Research Proposals (Ready for Controlled Validation)

---

## Proposal 1: **CF-QE — Counterfactual Fluency-Adequacy Residual Factorization**

- **Abstract**: We propose **CF-QE**, an architectural mechanism that eliminates the target-fluency shortcut in multilingual QE (`Target-Only r = 0.3864 > Original r = 0.2653`) by decomposing the pooled `(src, mt)` representation into a target-only fluency component $\mathbf{z}(\emptyset, \text{mt})$ and its orthogonalized source-grounded adequacy residual $\mathbf{z}_{\text{adeq}}$.
- **Motivation & Gap**: *Behnke et al. (ACL 2022)* diagnosed partial-input fluency bias, and *Contrastive QE (ACL 2022)* penalized fluent-but-corrupted targets, but concatenated `[src; mt]` encoders still allow target-only fluency to dominate when cross-lingual alignment is weak (`ne-en` MAE `39.55`).
- **Formal Task & Architecture**:
```mermaid
flowchart LR
  A["(src, mt)"] --> E["MiniLM-L12 + AttnPool"] --> ZJ["z_joint"]
  B["('', mt)"] --> E --> ZF["z_fluency (stopgrad)"]
  ZJ --> ORTH["z_adeq = z_joint - proj(z_joint, z_fluency)"]
  ORTH --> H["Quality Head"]
  ZF --> FH["Aux Fluency Head"]
```
- **Mathematical Formulation**:
  $$\mathbf{z}_{\text{adeq}} = \mathbf{z}(\text{src}, \text{mt}) - \frac{\langle \mathbf{z}(\text{src}, \text{mt}),\, \tilde{\mathbf{z}}_f \rangle}{\|\tilde{\mathbf{z}}_f\|_2^2 + \epsilon} \tilde{\mathbf{z}}_f, \quad \tilde{\mathbf{z}}_f = \text{stopgrad}(\mathbf{z}(\emptyset, \text{mt}))$$
  $$\mathcal{L} = \lambda_{\text{reg}}\text{SmoothL1}(\hat{\mu}(\mathbf{z}_{\text{adeq}}), \tilde{y}) + \lambda_{\text{cf}}\max\big(0,\, \delta - [\hat{\mu}(\mathbf{z}_{\text{adeq}}) - \hat{\mu}(\mathbf{z}_{\text{foil}})]\big)$$
- **Pseudocode**:
```python
z_joint = pool(encoder(src, mt))
z_flu = pool(encoder("", mt)).detach()
proj = (z_joint * z_flu).sum(-1, keepdim=True) / (z_flu.pow(2).sum(-1, keepdim=True) + 1e-6) * z_flu
z_adeq = z_joint - proj
pred = head(z_adeq)
```
- **Training, Baselines & Ablations**: 2 epochs on `train.parquet` (2,400 rows, batch 32, MiniLM-L12); compare against `v22_exp1`, *Contrastive QE* (target-noise), and `CF-QE` without orthogonal projection vs. without foil margin.
- **Metrics & Stats**: Pooled $r$, Unseen `X-en` $r$, Source-Necessity Gap $\Delta r_{\text{src}} = r(\text{src}, \text{mt}) - r(\emptyset, \text{mt})$, $B=5,000$ paired stratified bootstrap.
- **Compute & Failure Condition**: ~25 min/seed on CPU. **Falsified** if $\Delta r_{\text{src}}$ stays $\le 0$ or unseen `X-en` correlation fails to beat `v22_exp1`.

---

## Proposal 2: **EditSev-QE — Post-Edit-Derived Continuous Token Severity Aggregation**

- **Abstract**: Ground-truth binary `OK/BAD` density in `IndicQE-APE` correlates at only `r = -0.133` with human DA. **EditSev-QE** derives continuous token-level semantic severity weights $s_t^* \in [0, 1]$ from paired `(mt, post_edit, wtag)` and learns a severity-weighted aggregation bottleneck $\hat{y} = 100 \cdot \sigma(b - \sum_t \alpha_t \hat{s}_t)$.
- **Architecture & Math**:
  $$s_t^* = \text{wtag}_t \cdot \Big(w_{\text{del/sub}} \cdot \big(1 - \cos(\mathbf{e}_t^{\text{mt}}, \mathbf{e}_{\text{aligned}}^{\text{pe}})\big)\Big), \quad \hat{y} = 100 \cdot \sigma\Big(b - \sum_{t=1}^L \alpha_t \hat{s}_t\Big)$$
- **Baselines, Ablations & Compute**: Compare against `v22_exp1` (Focal binary) and `v21_d` (binary consistency); 2 epochs CPU (~22 min/seed). **Falsified** if $s_t^*$ correlates $< 0.25$ with `da_mean` or Token AUROC stays $< 0.58$.

---

## Proposal 3: **Anchor-QE — Direction-Normalized Anchor-Relative Quality**

- **Abstract**: To cancel the 25–40 point cross-direction DA offset (`ne-en` `36.4` vs `train` `76.1`) without target labels, **Anchor-QE** predicts quality relative to an unlabeled direction-matched pseudo-reference / back-translation anchor $\mathbf{z}(\text{src}, \text{mt}_{\text{anchor}})$.
- **Math**: $\hat{y} = \hat{y}_0(\text{dir}) + g(\mathbf{z}(\text{src}, \text{mt}) - \mathbf{z}(\text{src}, \text{mt}_{\text{anchor}}))$.
- **Limitations & Compute**: Requires an external MT model to generate `mt_anchor` for each direction (higher inference cost); **falsified** if anchor quality itself varies unpredictably across `ne-en`/`si-en`.
