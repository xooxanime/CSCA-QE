# Top Five Architectures — Detailed Technical Specification (Section 11)

---

## 1. `BICAS-QE`: Bidirectional Cross-Attention Sufficiency-Gated QE (Rank #1, Score: 8.52)

### Architecture Diagram
```mermaid
flowchart LR
    IN["Input: [CLS] src [SEP] mt [SEP]"] --> ENC["MiniLM-L12 / XLM-R Encoder"]
    ENC --> SPLIT["Token Splitter: H_src (Ls x d), H_mt (Lt x d)"]
    SPLIT --> ALIGN["Bidirectional Cross-Attention Matrix A (Ls x Lt)"]
    ALIGN --> COV["Coverage & Residual Readout:\n1) Aligned Evidence z_align\n2) Omission Mass u_omit\n3) Addition Mass u_add\n4) Alignment Entropy H(A)"]
    COV --> SUFF["Evidence Sufficiency Gate S(x) in [0,1]"]
    COV --> ADEQ["Adequacy & DA Regressor y_hat"]
    SUFF & ADEQ --> OUT["Conditional Reliability sigma_cond & Selective Abstention"]
```

### Mathematical Definition
Given contextual token states $H_s \in \mathbb{R}^{L_s \times d}$ and $H_t \in \mathbb{R}^{L_t \times d}$:
$$A_{ij} = \text{softmax}_j\!\left(\frac{(W_q H_s)_i^T (W_k H_t)_j}{\sqrt{d_k}}\right), \quad \tilde{A}_{ij} = \text{softmax}_i\!\left(\frac{(W_q H_s)_i^T (W_k H_t)_j}{\sqrt{d_k}}\right)$$
$$c^{\text{src}}_i = \max_j \tilde{A}_{ij}, \quad c^{\text{mt}}_j = \max_i A_{ij}, \quad u_{\text{omit}} = \text{mean}_i(1 - c^{\text{src}}_i), \quad u_{\text{add}} = \text{mean}_j(1 - c^{\text{mt}}_j)$$
$$z_{\text{align}} = \text{Pool}(A H_t \oplus \tilde{A}^T H_s), \quad S(x) = \sigma\!\left(w_s^T [\bar{c}^{\text{src}}; \bar{c}^{\text{mt}}; H(A); H(\tilde{A}); \|z_{\text{align}}\|_2]\right)$$
$$\hat{y} = f_{\text{DA}}(z_{\text{align}}, u_{\text{omit}}, u_{\text{add}}), \quad \hat{\sigma}_{\text{cond}}(x) = \frac{\text{Softplus}(g_\sigma(z_{\text{align}}))}{S(x) + \epsilon}$$

### Pseudocode
```python
def forward(input_ids, attention_mask, src_mask, mt_mask):
    H = encoder(input_ids, attention_mask)
    Hs, Ht = extract_spans(H, src_mask, mt_mask)
    logits = (Hs @ Wq) @ (Ht @ Wk).T / sqrt(dk)
    A_s2t = softmax(logits, dim=-1)   # over mt tokens
    A_t2s = softmax(logits, dim=-2)   # over src tokens
    u_omit = (1.0 - A_t2s.max(dim=-1).values).mean(dim=-1, keepdim=True)
    u_add  = (1.0 - A_s2t.max(dim=-2).values).mean(dim=-1, keepdim=True)
    ent = alignment_entropy(A_s2t, A_t2s)
    z_align = pool_aligned(Hs, Ht, A_s2t, A_t2s)
    S = sigmoid(suff_head([u_omit, u_add, ent, norm(z_align)]))
    y_hat = da_head([z_align, u_omit, u_add])
    sigma = softplus(unc_head(z_align)) / (S + 1e-3)
    return y_hat, S, sigma
```

- **Complexity:** $O(L_s L_t d_k)$ on top of $O((L_s+L_t)^2 d)$ encoder (+8% FLOPs at `max_len=128`).
- **Closest Methods:** COMETKiwi (Rei 2022), BERTScore (Zhang 2020), PVI (Ethayarajh 2022).
- **Novelty Comparison:** Unlike COMETKiwi (flat scalar-mix pooling) and BERTScore (no reliability/abstention), `BICAS-QE` couples explicit bidirectional alignment coverage & entropy directly to a self-supervised test-time sufficiency gate $S(x)$ that scales conditional uncertainty $\hat{\sigma}_{\text{cond}}$.
- **Failure Modes:** Could confuse genuine high-omission translations (valid low DA) with missing-evidence inputs unless trained with both intact-low-DA and synthetic counterfactual-degradation pairs.
- **Min Validation Exp:** Train on `train.parquet` (`en-X` + synthetic `50%`/`100%`/shuffle counterfactuals for $S$); test `Exp B` (`X-en` `AURC`, `Unc_Err_Spearman`) and `Exp C` (monotonic $S(x)$ drop).

---

## 2. `EIB-SR`: Evidential Information Bottleneck with Sufficiency Routing (Rank #2, Score: 7.92)

### Architecture Diagram
```mermaid
flowchart LR
    ENC["MiniLM-L12 Encoder -> H_src, H_mt"] --> PRIOR["Alignment Prior Net: sigma_align(H_src, H_mt)"]
    ENC --> VIB["Stochastic Bottleneck: q(z | H) = N(mu_z, sigma_z^2)"]
    PRIOR & VIB --> KL["Alignment-Conditioned KL Penalty"]
    VIB --> NIG["Evidential NIG Head (gamma, nu, alpha, beta)"]
    NIG --> OUT["y_hat = gamma, Var_epi, Abstain Gate"]
```

### Mathematical Definition
$$\mathcal{L}_{\text{EIB-SR}} = \mathcal{L}_{\text{NIG}}(y; \gamma, \nu, \alpha, \beta) + \beta_{\text{IB}} \, D_{\text{KL}}\!\left(q(z \mid x) \,\|\, \mathcal{N}(0, \sigma_{\text{align}}^2(x) I)\right)$$
where $\sigma_{\text{align}}^2(x) = \sigma_0^2 + \gamma_{\text{align}}(1 - \bar{c}_{\text{bi}}(x))$ widens the prior when cross-lingual alignment is weak, forcing $q(z|x)$ toward high uncertainty and low NIG evidence $\nu$.

- **Complexity:** +5% FLOPs over MiniLM-L12.
- **Closest Methods:** Deep VIB (Alemi 2017) + Deep Evidential Regression (Amini 2020).
- **Novelty Comparison:** Replaces fixed isotropic prior $\mathcal{N}(0,I)$ with a cross-lingual alignment-conditioned prior, preventing Amini et al.'s OOD collapse.
- **Failure Modes:** VIB+NIG optimization instability; may require careful $\beta_{\text{IB}}$ annealing.
- **Min Validation Exp:** Compare `X-en` `Unc_Err_Spearman` and `90%` interval coverage vs `v22_exp2` and standard NIG.

---

## 3. `DSF-QE`: Dual-Scale Factorized QE (Rank #3, Score: 7.67)

### Architecture Diagram
```mermaid
flowchart LR
    ENC["MiniLM-L12 Encoder -> Z"] --> ZQ["Quality Stream z_q (Within-LP Z-score / Rank)"]
    ENC --> ZG["Group Stream z_g (LP Classifier + Mahalanobis OOD Gate)"]
    ZQ --> R["Relative Adequacy r_hat"]
    ZG --> MU["Bounded LP Prior mu_g * (1 - alpha_ood)"]
    R & MU --> Y["y_hat = r_hat + gated_mu_g, Risk Flag"]
```

### Mathematical Definition
$$\hat{y}(x) = \hat{r}(z_q) + (1 - \alpha_{\text{ood}}(z_g))\,\hat{\mu}(z_g), \quad \alpha_{\text{ood}}(z_g) = \sigma\!\left(\frac{d_M(z_g) - \tau}{\kappa}\right)$$
Trained with $\mathcal{L} = \mathcal{L}_{\text{within-LP}}(r, y_z) + \mathcal{L}_{\text{MSE}}(\hat{y}, y) + \lambda \|\text{Cov}(z_q, g)\|_F^2$.

- **Complexity:** +3% FLOPs.
- **Closest Methods:** GroupDRO (Sagawa 2020) + Lee et al. (2018) Mahalanobis OOD.
- **Novelty Comparison:** Explicitly avoids Zhao et al.'s (2019) invariance bound by keeping LP priors in a separate OOD-gated stream rather than erasing them.
- **Failure Modes:** `z_g` detects *any* unseen language as OOD even when `r(z_q)` is accurate.
- **Min Validation Exp:** Evaluate `Within-LP Macro r` and `Unseen X-en MAE` vs `v22_exp1` and `INLP`.

---

## 4. `EC-SNGP-QE`: Evidence-Coupled Spectral-Normalized GP QE (Rank #4, Score: 7.33)

### Architecture Diagram
```mermaid
flowchart LR
    ENC["MiniLM-L12 Encoder"] --> SN["Spectrally-Normalized Projection"]
    SN --> GP["Random Fourier Feature GP (Mean + Epistemic Var)"]
    SN --> ALE["Aleatoric Variance Head"]
    GP & ALE --> OUT["y_hat, Total Unc, Selective Abstention"]
```

### Mathematical Definition
Applies spectral normalization $\|W\|_2 \le c$ to projection layers and replaces linear output with Laplace-approximated RFF-GP: $\sigma_{\text{epi}}^2(x) = \phi(z)^T \Sigma \phi(z)$, combined with heteroscedastic $\sigma_{\text{ale}}^2(x)$.
- **Complexity:** +2% FLOPs.
- **Closest Methods:** SNGP (Liu et al., NeurIPS 2020) + Zerva et al. (EMNLP 2022).
- **Failure Modes:** Flags unseen scripts purely on input distance rather than adequacy evidence.
- **Min Validation Exp:** `X-en` `AURC` and `OOD AUROC` vs `v22_exp2` and `E5_Uncertainty`.

---

## 5. `CG-ConfQE`: Covariate-Continuous Group-Conditional Conformal QE (Rank #5, Score: 7.24)

### Architecture Diagram
```mermaid
flowchart LR
    QE["Frozen / Base QE Model -> y_hat"] --> COV["Reliability Covariates psi(x): alignment cov, LP entropy, latent dist"]
    COV --> PIN["Localized Conformal Quantile f(psi(x))"]
    QE & PIN --> INT["Interval [y_hat - f, y_hat + f] & Abstention"]
```

### Mathematical Definition
$\min_{f \in \mathcal{F}} \mathbb{E}_{\text{val}}[\rho_{1-\alpha}(|y - \hat{y}| - f(\psi(x)))] + \lambda \|f\|_2^2$ (Gibbs et al., 2025).
- **Complexity:** Zero neural training overhead (post-hoc CPU fit in <5s).
- **Closest Methods:** Zerva & Martins (TACL 2024) + Gibbs et al. (2025).
- **Failure Modes:** Cannot improve point-estimate ranking (`Within-LP r`), only interval calibration.
- **Min Validation Exp:** Calibrate on `val.parquet` (`en-X`), evaluate per-LP 90% coverage on `Full2443` (`en-X` and `X-en`).
