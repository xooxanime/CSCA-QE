# CSCA-QE v2: Architectural Enhancements and Research Design

**Project Identity:** Cross-Signal Consistency-Aware Quality Estimation (CSCA-QE)  
**Research Status:** Enhanced Generation (v2)  
**Scope:** Enhancing CSCA-QE architecture to compete with COMETKiwi and xCOMET while preserving core hypothesis, research identity, and historical experimental integrity.  

---

## 1. Executive Summary & Continuity

The central research hypothesis of CSCA-QE remains unchanged:
> *A multilingual Quality Estimation (QE) model jointly trained using sentence-level quality supervision and token-level error supervision, with cross-signal consistency learning, language-balanced ranking, and uncertainty estimation, can improve multilingual translation quality estimation and error detection over existing standalone approaches.*

In the initial generation (v1), CSCA-QE was implemented on a lightweight backbone (`paraphrase-multilingual-MiniLM-L12-v2`). The experimental trajectory demonstrated that while sentence-level correlation improved from E1 (Pearson r = 0.1894) to E5 (Pearson r = 0.3176), token-level BAD-F1 suffered severe degradation from E2 (0.3880) to E3 (0.0850) and E4 (0.0779), recovering partially to 0.2984 in E5.

Rather than abandoning CSCA-QE, v2 directly diagnoses and rectifies these failure modes through principled architectural enhancements:
1. **Stronger Pretrained Backbone:** Upgrading from 33M-parameter MiniLM to a strong multilingual encoder (`FacebookAI/xlm-roberta-base` and InfoXLM-large from `Unbabel/wmt22-cometkiwi-da`).
2. **Adaptive Cross-Signal Consistency:** Replacing the rigid linear density-degradation penalty with a severity-aware, confidence-weighted, gated formulation with a stop-gradient boundary that protects token classification.
3. **Improved Language-Balanced Ranking:** Enforcing strict within-language pairing and language-conditioned z-score score standardization to eliminate cross-lingual scale distortion.
4. **Error Detection Protection:** Deploying class-imbalanced Focal Loss ($\alpha=0.65, \gamma=2.0$) and PCGrad (Projecting Conflicting Gradients) to eliminate destructive multi-task gradient interference.
5. **Uncertainty-Aware Task Fusion:** Conditioning cross-signal consistency on predictive uncertainty ($\exp(-\sigma^2)$) to prevent uncertain sentence predictions from corrupting token representations.

---

## 2. Forensic Diagnosis of CSCA-QE v1 Weaknesses

### 2.1 The BAD-F1 Collapse (E2 $\to$ E3 $\to$ E4)

In E2, multitask training (Sentence Regression + Token Classification) achieved BAD-F1 = 0.3880. When Cross-Signal Consistency Loss was introduced in E3, BAD-F1 dropped precipitously to 0.0850.

Our independent audit identified the mathematical mechanism:
1. **Decision Boundary Shift:** The consistency loss enforced $\text{bad\_density} \approx 1 - \frac{\hat{y}}{100}$. For typical MT sentences with scores around 50–65, this forced mean $P(\text{BAD}) \approx 0.35 - 0.50$. Consequently, the entire output probability distribution shifted below the fixed 0.50 decision threshold, causing the model to predict BAD on only 3.5% of tokens (vs. true prevalence of 39.6%). Recall collapsed to 0.046.
2. **Gradient Magnitude Disparity:** Regression loss was $\sim 73.0$ while token loss was $\sim 0.70$. Gradients from the sentence objective overpowered the token head by 105:1.
3. **Flawed Monotonicity Assumption:** The benchmark exhibits signal-conflict instances (`axis_a4`) where a sentence with a single catastrophic error receives a very low DA score despite having only one BAD token. A linear equality $\text{density} = \text{degradation}$ penalizes the model for accurately predicting low density when the sentence score is low.

---

## 3. Detailed Architectural Enhancements (CSCA-QE v2)

```
                            +-----------------------------------------------+
                            |              Input Pair: (src, mt)            |
                            +-----------------------------------------------+
                                                    |
                                                    v
                            +-----------------------------------------------+
                            |   Pretrained Multilingual Encoder Backbone    |
                            |   (InfoXLM-large / XLM-RoBERTa-base)          |
                            +-----------------------------------------------+
                                         |                      |
                    (Pooled Sequence Mean)                      (Token Hidden States)
                                 |                                      |
                                 v                                      v
        +-----------------------------------+          +-----------------------------------+
        |  Heteroscedastic Regression Head  |          |   Token Error Detection Head      |
        |  predicts (y_hat, log sigma^2)    |          |   with Focal Loss (alpha, gamma)  |
        +-----------------------------------+          +-----------------------------------+
             |                          |                   |                      |
             | (Uncertainty exp(-s))    |                   |                      |
             v                          v                   v                      v
    +------------------+     +-----------------------------------+     +-----------------------+
    | Heteroscedastic  |     | Adaptive Cross-Signal Consistency |     | Token Focal Loss      |
    | Regression Loss  |     | - Severity-Aware Square-Root Map  |     | - Addresses 40% / 60% |
    |                  |     | - Confidence Weighting            |     |   class imbalance     |
    |                  |     | - Stop-Grad into Token Head       |     | - Hard negative mine  |
    +------------------+     | - Uncertainty Attenuation         |     +-----------------------+
                             | - Learnable Gate                  |
                             +-----------------------------------+
                                        |
                                        v
                             +-----------------------------------+
                             | Improved Within-Language Ranking  |
                             | - Strict same-pair (i, j) sampling|
                             | - z-score normalized margins      |
                             +-----------------------------------+
                                        |
                                        v
                             +-----------------------------------+
                             |     Gradient Surgery (PCGrad)     |
                             |  Project conflicting task grads:  |
                             |  <g_reg, g_tok> >= 0 guaranteed   |
                             +-----------------------------------+
```

### 3.1 Component A: Adaptive Cross-Signal Consistency

The enhanced consistency loss replaces the unconstrained L1 objective with:

$$L_{\text{adaptive\_cons}} = \sigma(\theta_{\text{gate}}) \cdot \left[ L_{\text{agreement}} + 0.5 \cdot L_{\text{concordance}} \right]$$

Where:
1. **Stop-Gradient Protection:** 
   $$\tilde{p}_i = \text{detach}(P(\text{BAD}_i))$$
   The consistency loss optimizes the sentence representation to reflect token error evidence without distorting the token classification head's decision boundary.
2. **Confidence-Weighted Density:**
   $$w_i = 2 \cdot |P(\text{BAD}_i) - 0.5| \cdot m_i$$
   $$\text{bad\_density} = \frac{\sum_i \tilde{p}_i w_i}{\sum_i w_i + \epsilon}$$
3. **Severity-Aware Sub-Linear Mapping:**
   $$\text{mapped\_density} = \sqrt{\text{bad\_density}}$$
   Reflects that low BAD token density ($5\%$) can correspond to substantial sentence degradation ($40\%$) when severe semantic errors occur.
4. **Uncertainty Attenuation:**
   $$L_{\text{agreement}} = \text{SmoothL1}(\text{mapped\_density}, 1 - \frac{\hat{y}}{100}) \cdot \exp\left(-\frac{\sigma^2}{2 \bar{\sigma}^2}\right)$$
   When the model has high uncertainty about sentence quality, it does not enforce consistency.
5. **Learnable Gate:** $\sigma(\theta_{\text{gate}})$ is initialized to $\approx 0.12$ and updated via gradient descent.

### 3.2 Component B: Improved Language-Balanced Ranking

Raw DA scores cannot be directly ranked across different language pairs due to annotator bias and language-specific difficulty differences. The improved ranking loss enforces:

1. **Strict Within-Language Pairing:** Pairs $(i, j)$ are formed exclusively when $\text{lang\_pair}(i) = \text{lang\_pair}(j)$.
2. **Language-Conditioned Standardization:**
   $$z_{i, l} = \frac{y_{i, l} - \mu_l}{\sigma_l + \epsilon}$$
3. **Adaptive Pairwise Margin:**
   $$L_{\text{rank}} = \frac{1}{|P_l|} \sum_{(i, j) \in P_l} \max\left(0, m \cdot (z_{i} - z_{j}) - (\hat{y}_i - \hat{y}_j)\right)$$
   where $P_l = \{(i, j) \mid \text{lang}_i = \text{lang}_j, z_i - z_j > 0.25\}$.

### 3.3 Component C: Error Detection Protection (Focal Loss & PCGrad)

To address the 60% OK / 40% BAD class imbalance and prevent gradient overpowering:
1. **Token Focal Loss:**
   $$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
   with $\alpha = 0.65$ for BAD, $\gamma = 2.0$.
2. **PCGrad (Gradient Surgery):**
   When the gradient of the regression loss $g_{\text{reg}}$ and token loss $g_{\text{tok}}$ have negative inner product $\langle g_{\text{reg}}, g_{\text{tok}} \rangle < 0$, the conflicting component is projected out:
   $$g_{\text{tok}} \leftarrow g_{\text{tok}} - \frac{\langle g_{\text{tok}}, g_{\text{reg}} \rangle}{\|g_{\text{reg}}\|^2} g_{\text{reg}}$$
   This guarantees that multi-task learning cannot degrade one task to improve the other.

---

## 4. Experimental Plan & Baseline Matrix

### 4.1 Controlled Experimental Suite

| Exp ID | Backbone | Consistency | Ranking | Error Detection | Uncertainty |
|---|---|---|---|---|---|
| **E6** | XLM-R / InfoXLM | Original v1 (fixed L1) | Original v1 (global) | Standard CE (w=1.0) | Heteroscedastic |
| **E7** | XLM-R / InfoXLM | **Adaptive (severity, stop-grad)** | Original v1 (global) | Focal Loss ($\alpha=0.65$) | Heteroscedastic |
| **E8** | XLM-R / InfoXLM | **Adaptive (severity, stop-grad)** | **Within-Language z-score** | Focal Loss ($\alpha=0.65$) | Heteroscedastic |
| **E9** | XLM-R / InfoXLM | **Adaptive (severity, stop-grad)** | **Within-Language z-score** | **Focal Loss + PCGrad** | Heteroscedastic |
| **E10** | XLM-R / InfoXLM | **Adaptive + Gated + Fusion** | **Within-Language z-score** | **Focal Loss + PCGrad** | **Uncertainty-Conditioned Fusion** |

### 4.2 Fair Baseline Comparison Matrix (Identical 2,500 Test Slice)

All systems evaluated on the exact same 2,500 challenge test slice:
- **COMETKiwi Official Checkpoint (`wmt22-cometkiwi-da`):** Direct zero-shot evaluation of official published model weights.
- **Original MiniLM CSCA-QE (E1–E5):** Preserved lightweight baselines from Generation 1.
- **Strong Pretrained Backbone (E6):** Baseline transfer from XLM-R.
- **CSCA-QE v2 (E10):** Full enhanced model.
