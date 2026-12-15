# Mathematical Formulation of BICAS-QE (Phase C)

## 1. Representations
Let $x = (s, t)$ be a source-MT pair. The Transformer encoder produces $H = \text{Enc}(x) \in \mathbb{R}^{L \times d}$, split into source states $H_s \in \mathbb{R}^{L_s \times d}$ and MT states $H_t \in \mathbb{R}^{L_t \times d}$, plus pooled representation $z_{\text{pool}} = \text{AttnPool}(H) \in \mathbb{R}^d$.

## 2. Bidirectional Cross-Attention Evidence
With learned projections $Q = H_s W_q, K = H_t W_k \in \mathbb{R}^{\cdot \times d_k}$ and normalized states $\hat{H}_s, \hat{H}_t$:
$$A_{s \to t} = \text{softmax}_{\text{col}}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) \in \mathbb{R}^{L_s \times L_t}, \quad A_{t \to s} = \text{softmax}_{\text{row}}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) \in \mathbb{R}^{L_s \times L_t}$$
Raw bidirectional cosine matrix $C = \hat{H}_s \hat{H}_t^T \in [-1, 1]^{L_s \times L_t}$ yields:
$$u_{\text{omit}}(x) = \frac{1}{L_s}\sum_{i=1}^{L_s} \left(1 - \max_j \text{clip}(C_{ij}, 0, 1)\right), \quad u_{\text{add}}(x) = \frac{1}{L_t}\sum_{j=1}^{L_t} \left(1 - \max_i \text{clip}(C_{ij}, 0, 1)\right)$$
$$H_{\text{align}}(x) = \frac{1}{2}\left(\frac{-\sum_{i,j} A_{s\to t, ij} \log A_{s\to t, ij}}{L_s \log L_t} + \frac{-\sum_{i,j} A_{t\to s, ij} \log A_{t\to s, ij}}{L_t \log L_s}\right)$$

## 3. Fertility-Normalized Evidence & Sufficiency Score
To prevent agglutinative Indic morphology from inflating $u_{\text{omit}}$ or $H_{\text{align}}$, let $f_s = L_s / |W_s|$ (subwords per word) and $r_{\text{len}} = |\log((L_t+1)/(L_s+1))|$. We residualize:
$$\tilde{u}_{\text{omit}}(x) = u_{\text{omit}}(x) - \hat{\beta}^T [1, \log f_s, r_{\text{len}}]$$
The structured evidence vector is $e(x) = [\tilde{u}_{\text{omit}}(x),\; u_{\text{add}}(x),\; H_{\text{align}}(x),\; d_{\text{M}}(z_{\text{pool}})]$, and the **Evidence Sufficiency Score** is:
$$S(x) = \sigma\!\left(w_S^T e(x) + b_S\right) \in (0, 1)$$

## 4. Quality Prediction, Conditional Reliability & Abstention
$$\hat{y}(x) = f_{\text{DA}}(z_{\text{align}}(x), z_{\text{pool}}(x)), \quad \hat{\sigma}_{\text{cond}}(x) = \frac{\text{Softplus}(g_\sigma(z_{\text{pool}}(x)))}{S(x) + \epsilon}$$
Abstention decision at risk threshold $\tau$:
$$\text{Abstain}(x) = \mathbb{I}\!\left[\hat{\sigma}_{\text{cond}}(x) > \tau \;\lor\; S(x) < \tau_S\right]$$

## 5. Ground-Truth Label Limitation & Defensible Training Methodology
- **No ground-truth evidence-sufficiency labels exist** in `IndicQE-APE` or `WMT QE` datasets.
- Therefore, $S(x)$ **cannot** be trained with supervised sufficiency labels; it must be derived from a combination of:
  1. **Self-supervised evidence consistency** during training (ranking intact pairs above partial-source/shuffled counterfactuals on `train.parquet`, **strictly separate** from natural unperturbed evaluation), AND
  2. **Post-hoc quantile/conformal calibration** on `val.parquet` (`en-X` residuals $|y - \hat{y}|$) using Gibbs et al. (2025) covariate-conditional conformalization over $e(x)$.
- **Falsification Rule:** Because synthetic perturbations are used to shape $S(x)$, **synthetic perturbation tests cannot prove real-world efficacy**. Efficacy is only accepted if $e(x)$ / $S(x)$ improves **within-LP `Excess-AURC` and `Unc_Err_Spearman` on natural, unperturbed `Full2443` (`ne-en`, `si-en`, `et-en`, `en-X`)** over `SNGP` and `Mahalanobis LP-OOD`.
