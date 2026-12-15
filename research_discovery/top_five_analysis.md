# Top 5 Novelty Candidates & Minimum Viable Experiment (MVE) Plans

## Part 1: Detailed Analysis of the Top 5 Candidates

### Rank 1 (Score: 8.40): **C2 — Subspace Mean-Centering & Outlier-Dimension Whitening for Zero-Shot `X-en` QE**
1. **Motivation**: Our audit proved that `v22_exp1` achieves positive within-language correlation on unseen `et-en` (`0.215`) and `si-en` (`0.182`), yet suffers a **26–40 point MAE offset** because MiniLM-L12 shifts `X-en` embeddings into a different affine subspace (`ne-en` pred mean `75.0` vs. true `36.4`).
2. **Formal Definition**: Given frozen or fine-tuned encoder representations $\mathbf{h}_i = f_\theta(x_i) \in \mathbb{R}^H$, find a transformation $T_{\ell}(\mathbf{h}_i)$ using **unlabeled** `(src, mt)` pairs from target direction $\ell$ that aligns $\mathbf{h}_i$ to the source training manifold $\mathcal{M}_{\text{en-X}}$.
3. **Math**: Compute direction-specific mean $\boldsymbol{\mu}_\ell = \mathbb{E}_{x \in \mathcal{D}_\ell}[\mathbf{h}(x)]$ and covariance $\boldsymbol{\Sigma}_\ell$, or zero out top-$k$ anisotropic outlier dimensions $\mathcal{O}$ (`Hämmerl et al., 2023`), then map $\tilde{\mathbf{h}}_i = \mathbf{W}_{\text{en-X}}^{1/2}\boldsymbol{\Sigma}_\ell^{-1/2}(\mathbf{h}_i - \boldsymbol{\mu}_\ell) + \boldsymbol{\mu}_{\text{en-X}}$.
4. **Algorithm / Architecture**: Zero new parameters; operates on `v22_exp1_attn_focal` pooled embeddings prior to the regression head (or during inference on unlabeled target-direction batches).
5. **Training & Inference**: Train standard `v22_exp1` (2 epochs); at inference on an unseen direction $\ell$, compute $\boldsymbol{\mu}_\ell, \boldsymbol{\Sigma}_\ell$ over the unlabeled `(src, mt)` test/dev stream (no labels used!) and apply subspace alignment.
6. **Datasets & Baselines**: IndicQE-APE matched 2,500 slice; compare against raw `v22_exp1`, global affine calibration, and `COMETKiwi`.
7. **Ablations**: Mean-centering only vs. outlier-dimension removal vs. full ZCA whitening; batch size sensitivity.
8. **Metrics & Stats**: Pooled Pearson $r$, Cross-Lingual $r$, `ne-en`/`si-en` MAE, paired stratified bootstrap ($B=5,000$).
9. **Limitations & Cost**: Requires an unlabeled batch of target-direction sentences (~100–200 samples); negligible CPU cost (<5 seconds on existing `v22_exp1` checkpoints!).

---

### Rank 2 (Score: 8.00): **C1 — Post-Edit-Derived Continuous Token Error Severity Supervision**
1. **Motivation**: Our audit proved ground-truth `r(da_mean, bad_ratio) = -0.1331` in train and `-0.0388` in `en-ta`, falsifying unweighted `OK/BAD` density consistency.
2. **Formal Definition**: Replace binary `wtag` $\in \{0, 1\}$ with continuous severity $s_t \in [0, 1]$ derived from `(mt, post_edit, wtag)` using edit type (deletion/substitution of content/entity/negation vs. inflection/punctuation) + cross-lingual embedding shift between `mt` and `post_edit`.
3. **Math**: $\mathcal{L}_{\text{sev}} = \text{BCE/MSE}(\hat{s}_t, s_t^*)$ and severity-weighted consistency $\text{SmoothL1}(\sum_t \hat{s}_t / L, 1 - \tilde{y}_i)$.
4. **Baselines & Ablations**: `v22_exp1` (Focal binary) vs. binary `wtag` consistency (`v21_d`) vs. continuous severity consistency.
5. **Limitations & Cost**: Requires `post_edit` alignment in `train.parquet`; 2 epochs CPU (~20 min).

---

### Rank 3 (Score: 7.83): **C3 — Causal Source-Necessity Regularization (Anti-Fluency-Shortcut)**
1. **Motivation**: MiniLM-L12 predicts `75–85` DA on low-quality `ne-en`/`si-en` sentences largely because the English MT output is fluent.
2. **Formal Definition**: For each training pair $(x_{\text{src}}, x_{\text{mt}})$, construct a fluent-target counterfactual $(x_{\text{src}}^{\text{foil}}, x_{\text{mt}})$ where $x_{\text{src}}^{\text{foil}}$ is an in-batch mismatched or entity-swapped source sentence.
3. **Math**: $\mathcal{L}_{\text{cf}} = \max\big(0,\, \delta - (\hat{\mu}(x_{\text{src}}, x_{\text{mt}}) - \hat{\mu}(x_{\text{src}}^{\text{foil}}, x_{\text{mt}}))\big)$ added to `v22_exp1`.
4. **Baselines & Ablations**: `v22_exp1` vs. target-corruption contrastive (`Contrastive QE`) vs. source-foil counterfactual margin.
5. **Limitations & Cost**: Doubles forward pass batch size (1 extra foil pass); ~30 min for 2 epochs on CPU.

---

### Rank 4 (Score: 7.58): **C12 — Latent-Variable Multi-Signal Fusion (DA + TER + WTAG + MQM)**
- Unifies the 4 partially observed annotation signals in `train.parquet` via a Dawid-Skene / latent quality model so the 60% of rows missing joint `DA+WTAG` still contribute calibrated supervision.

### Rank 5 (Score: 7.43): **C7 — Unsupervised Test-Time Calibration via Target-Language Prior Anchoring**
- Estimates an unsupervised direction-level quality prior from round-trip semantic similarity / token entropy to shift predictions on unseen `X-en` directions.

---

## Part 2: Minimum Viable Experiments (MVE) for Top 3 Candidates

| Candidate | Hypothesis to Falsify | Data & Split | Baseline | Success Criteria | Failure / Reject Criteria | Compute & Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MVE-1 (C2: Subspace Alignment)** | Unlabeled mean-centering / whitening aligns `X-en` embeddings to `en-X`, raising Pooled $r$ & lowering `ne-en`/`si-en` MAE. | Existing `v22_exp1` checkpoints (Seeds 42, 43, 44) on matched 2,500 challenge slice (no test labels used for alignment). | Raw `v22_exp1` (`r=0.2956`, `MAE=18.75`, `ne-en MAE=39.55`). | Pooled $r \ge 0.34$ ($p < 0.01$ bootstrap) and `ne-en`/`si-en` MAE drops by $\ge 5$ points across all 3 seeds. | Pooled $r$ improves $< 0.01$ or `en-X` within-LP $r$ degrades. | **0 training epochs** (reuses checkpoints); **< 2 minutes** on CPU. |
| **MVE-2 (C1: Post-Edit Severity)** | Severity-weighted token labels from `(mt, post_edit)` correlate higher with `da_mean` than binary `bad_ratio` (`r=-0.133`) and improve QE. | `train.parquet` (2,400), `val.parquet` (1,000), matched 2,500 test slice. | `v22_exp1` (Focal binary) and `v21_d` (binary consistency). | Derived severity correlation with `da_mean` $|r| \ge 0.35$, and Token AUROC $\ge 0.62$ or Pooled $r \ge 0.32$. | Derived severity $|r| < 0.20$ with `da_mean` or no gain over `v22_exp1`. | 2 epochs CPU (**~22 minutes** per seed). |
| **MVE-3 (C3: Source-Necessity Foil)** | Enforcing a counterfactual margin against mismatched sources reduces fluency bias and improves `ne-en`/`si-en` ranking. | `train.parquet` (2,400), `val.parquet` (1,000), matched 2,500 test slice + source-ablation test. | `v22_exp1` (`Macro r=0.2766`, `ne-en r=0.092`). | Source-ablation drop increases by $\ge 2\times$ AND `ne-en`/`si-en` within-LP $r$ improves by $\ge +0.05$ ($p < 0.01$). | Only improves synthetic source-swap accuracy without improving real OOD `X-en` correlation. | 2 epochs CPU (**~30 minutes** per seed). |
