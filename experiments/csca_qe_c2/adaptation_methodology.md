# Adaptation Methodology & Mathematical Analysis

Let $\mathbf{z} \in \mathbb{R}^{384}$ be the `LightweightAttentionPooling` output fed into `HeteroscedasticSentenceHead`. Source statistics $(\boldsymbol{\mu}_s, \boldsymbol{\sigma}_s, \boldsymbol{\Sigma}_s)$ are estimated from `train.parquet` ($N=2,400$, no labels). Target statistics $(\boldsymbol{\mu}_t, \boldsymbol{\sigma}_t, \boldsymbol{\Sigma}_t)$ are estimated per direction from the disjoint unlabeled adaptation pool ($N \approx 804\text{--}1,763$ per LP, no labels).

| Method | Transformation $\tilde{\mathbf{z}}$ | Invertible? | Preserves MLP Origin? |
| :--- | :--- | :---: | :---: |
| **`E0_baseline`** | $\mathbf{z}$ | Yes | Yes |
| **`E1_mean_center`** | $(\mathbf{z} - \boldsymbol{\mu}_t) + \boldsymbol{\mu}_s$ | Yes | Yes |
| **`E1b_zero_center`** | $\mathbf{z} - \boldsymbol{\mu}_t$ | Yes | **No** (shifts to origin $\to$ sigmoid 50) |
| **`E2_var_norm`** | $\frac{\boldsymbol{\sigma}_s}{\boldsymbol{\sigma}_t + \epsilon} \odot (\mathbf{z} - \boldsymbol{\mu}_t) + \boldsymbol{\mu}_s$ | Yes | Yes |
| **`E3_reg_whiten`** | $\mathbf{z} \mathbf{W}^\top$, $\mathbf{W} = (\boldsymbol{\Sigma}_s + 0.1\mathbf{I})^{1/2}(\boldsymbol{\Sigma}_t + 0.1\mathbf{I})^{-1/2}$ | Yes | **No** (mean unaligned) |
| **`E4_outlier_rem`** | $\tilde{z}_d = \mu_{s,d}$ for top-10 shifted dims $d \in \mathcal{O}_{10}$, else $z_d$ | **No** | Partially |
| **`ZCA_whiten`** | $(\mathbf{z} - \boldsymbol{\mu}_t)(\boldsymbol{\Sigma}_t + 10^{-3}\mathbf{I})^{-1/2}$ | Yes | **No** (origin + unit scale mismatch) |
| **`PCA_whiten`** | $(\mathbf{z} - \boldsymbol{\mu}_t)\mathbf{U}_t\mathbf{\Lambda}_t^{-1/2}$ | Yes | **No** (rotates neuron basis!) |
| **`CORAL`** | $(\mathbf{z} - \boldsymbol{\mu}_t)\mathbf{W}_{\lambda=1.0}^\top + \boldsymbol{\mu}_s$ | Yes | Yes |
| **`E5_center_whiten`** | $(\mathbf{z} - \boldsymbol{\mu}_t)\mathbf{W}_{\lambda=0.1}^\top + \boldsymbol{\mu}_s$ | Yes | Yes |
| **`E6_full_c2`** | Dampen $\mathcal{O}_{10}$ ($0.5 z_d + 0.5 \mu_{s,d}$), then `E5_center_whiten` | Yes | Yes |

### Numerical Stability
Symmetric eigendecomposition (`np.linalg.eigh`) with regularization $\lambda \in \{10^{-3}, 0.1, 1.0\}$ and eigenvalue clipping $\ge 10^{-6}$ prevented any singular covariance inversions across all 9 language pairs and 3 seeds.
