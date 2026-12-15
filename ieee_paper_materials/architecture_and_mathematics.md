# Architecture and Mathematical Specification — CSCA-QE (Parts 3 & 4)

All equations below are `[VERIFIED FROM SOURCE CODE]` across `src/`, `experiments/csca_qe_v2/src/`, `experiments/csca_qe_v21/src/`, and `experiments/csca_qe_v22/src/`.

---

## 1. Backbone & Input Representation
- **Primary Backbone:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (12 Transformer layers, hidden size $d = 384$, SentencePiece multilingual vocab, `max_length = 128`, `118M` params) — used in `v1 (E1–E5)`, `v2.1`, and `v2.2`.
- **v2 Backbone (`E6`, `E7`):** `FacebookAI/xlm-roberta-base` (12 layers, $d = 768$, `278M` params, `max_length = 128`).
- **Input Construction (`src/tokenizer.py`):** Concatenated cross-encoder sequence `x = [CLS] src [SEP] mt [SEP]` (or `<s> src </s> </s> mt </s>`), padded to batch max length $\le 128$ with `attention_mask` $M \in \{0, 1\}^{B \times L}$.
- **Encoder Output:** $H = \text{Encoder}(x, M) \in \mathbb{R}^{B \times L \times d}$.

## 2. Sentence Pooling Evolution
- **v1 (`src/model.py:91`):** CLS/BOS pooling: $z = H_{:, 0, :} \in \mathbb{R}^{B \times d}$.
- **v2 / v2.1 (`model_v2.py`, `model_v21.py`):** Masked mean pooling: $z = \frac{\sum_{t=1}^L M_t H_{:,t,:}}{\sum_{t=1}^L M_t}$.
- **v2.2 (`model_v22.py:35-45`):** Lightweight single-head additive attention pooling:
  $$\alpha_t = \frac{\exp(w_a^T H_{:,t,:}) \cdot M_t}{\sum_{k=1}^L \exp(w_a^T H_{:,k,:}) \cdot M_k}, \quad z = \sum_{t=1}^L \alpha_t H_{:,t,:} \in \mathbb{R}^{B \times d}$$

## 3. Sentence-Level Quality & Heteroscedastic Uncertainty Head
- **v1 (`src/regression_head.py`):** $\hat{y} = 100 \cdot \sigma(W_2\,\text{GELU}(W_1 z)) \in [0, 100]$, optional $s = \text{clamp}(W_s\,\text{GELU}(W_1 z), -4.6, 6.9)$.
  - Smooth L1 loss ($\beta = 2.0$) or Heteroscedastic Gaussian NLL on raw $[0, 100]$ scale:
    $$\mathcal{L}_{\text{NLL}}^{\text{v1}} = \frac{1}{2}\exp(-s)(y - \hat{y})^2 + \frac{1}{2}s$$
- **v2 / v2.1 / v2.2 (`model_v2.py`, `model_v22.py:47-61, 159-166`):** Target normalization $\tilde{y} = y / 100 \in [0, 1]$ to prevent degenerate log-variance inflation:
  $$\hat{\mu}_{\text{norm}} = \sigma(\text{MLP}(z)_0), \quad \hat{y} = 100\,\hat{\mu}_{\text{norm}}, \quad s = \text{clamp}(\text{MLP}(z)_1, -5.0, 5.0)$$
  $$\mathcal{L}_{\text{NLL}}^{\text{v2+}} = \frac{1}{2}\exp(-s)(\tilde{y} - \hat{\mu}_{\text{norm}})^2 + \frac{1}{2}s \quad \text{(or } \text{SmoothL1}(\hat{\mu}_{\text{norm}}, \tilde{y})\text{ when } \neg\text{use\_uncertainty)}$$

## 4. Token-Level Error Prediction Head
- **Logits:** $L_{\text{tok}} = \text{MLP}_{\text{tok}}(H) \in \mathbb{R}^{B \times L \times 2}$ (`0 = OK`, `1 = BAD`), with source/special/padding tokens masked as `target = -100`.
- **Weighted Cross-Entropy (`src/token_head.py`):** $w = [1.0, 3.5]$ over valid MT tokens (`target >= 0`).
- **Focal Loss (`focal_loss_v21.py`):** With $\alpha = 0.65$ for BAD (`1 - \alpha = 0.35` for OK) and $\gamma = 2.0$:
  $$\mathcal{L}_{\text{focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

## 5. Cross-Signal Consistency Mechanism
- **v1 (`src/consistency_loss.py` — Bidirectional Gradients, NO Stop-Gradient):**
  $$\bar{p}_{\text{BAD}} = \frac{\sum_{t \in \text{MT}} p(\text{BAD} \mid H_t)}{|\text{MT}|}, \quad \hat{e} = 1 - \text{clip}(\hat{y}/100, 0, 1)$$
  $$\mathcal{L}_{\text{cons}}^{\text{v1}} = \text{SmoothL1}(\text{ReLU}(|\hat{e} - \bar{p}_{\text{BAD}}| - 0.05), 0) + 0.5 \cdot \mathcal{L}_{\text{concordance}}$$
  *Discrepancy/Failure:* Gradients flow directly into `token_logits`, causing high-DA sentences to suppress BAD recall (`E3` BAD-F1 $= 0.0850$).
- **v2 / v2.1 / v2.2 (`adaptive_consistency_v21.py` — Gradient-Isolated + Severity Curve):**
  1. **Stop-Gradient:** $\tilde{p}_t = \text{sg}[p(\text{BAD} \mid H_t)]$.
  2. **Confidence Weighting:** $c_t = 2|\tilde{p}_t - 0.5| \in [0, 1]$; $\bar{p}_w = \frac{\sum_{t \in \text{MT}} c_t \tilde{p}_t}{\sum_{t \in \text{MT}} c_t}$.
  3. **Severity Curve:** $\psi(\bar{p}_w) = \sqrt{\max(\bar{p}_w, 10^{-6})}$.
  4. **Uncertainty Attenuation:** $w_{\text{unc}} = \text{sg}[\exp(-0.5 \sigma^2 / \bar{\sigma}^2)]$.
  5. **Learnable Gate:** $g = \sigma(\theta_g)$ (initialized $\theta_g = -1.5$):
     $$\mathcal{L}_{\text{cons}}^{\text{v2+}} = g \cdot \left(\text{mean}(w_{\text{unc}} \cdot \text{SmoothL1}(\psi(\bar{p}_w), 1 - \hat{\mu}_{\text{norm}})) + 0.5\,\mathcal{L}_{\text{conc}}\right)$$

## 6. Language-Balanced Ranking
- **v1 (`src/ranking_loss.py`):** Pairwise margin ranking on raw DA ($\Delta y \ge 5.0$, margin $m = 2.0$), prioritizing same-language pairs when present in batch.
- **v2.1 / v2.2 (`language_ranking_v21.py`):** Within-LP z-score standardization $z_i^{(g)} = (y_i - \mu_g)/\sigma_g$; for pairs with $\Delta z = z_i^{(g)} - z_j^{(g)} > 0.20$:
  $$\mathcal{L}_{\text{rank}}^{\text{v2+}} = \text{mean}_g\,\text{mean}_{i,j}\left(\text{ReLU}(0.15 \cdot \min(\Delta z, 2.0) - (\hat{\mu}_{\text{norm}, i} - \hat{\mu}_{\text{norm}, j}))\right)$$

## 7. Total Training Objective
$$\mathcal{L}_{\text{total}} = \lambda_{\text{reg}}\mathcal{L}_{\text{reg}} + \lambda_{\text{tok}}\mathcal{L}_{\text{tok}} + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}} + \lambda_{\text{rank}}\mathcal{L}_{\text{rank}}$$
- `v22_exp1`: $(\lambda_{\text{reg}}, \lambda_{\text{tok}}, \lambda_{\text{cons}}, \lambda_{\text{rank}}) = (20.0, 2.0, 0.0, 0.0)$ with `WeightedRandomSampler` across LPs.
- `v22_exp2`: $(25.0, 2.0, 0.15, 0.20)$ with `WeightedRandomSampler`.
