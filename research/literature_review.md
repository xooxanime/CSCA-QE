# Literature Review: Multilingual Quality Estimation for Indic Languages

## 1. Introduction and Overview
Machine Translation Quality Estimation (QE) aims to assess the translation quality of machine-translated text without access to reference human translations (Blatz et al., 2004; Specia et al., 2018). As neural machine translation (NMT) systems are deployed across linguistically diverse and low-resource Indic languages, reliable quality estimation becomes critical to gate low-quality outputs, trigger human post-editing, and prevent hallucinated or misleading translations in high-stakes domains (legal, medical, administrative).

This literature review analyzes state-of-the-art neural QE paradigms, identifies architectural limitations when applied to multilingual Indic contexts, and establishes the formal foundation for **Cross-Signal Consistency-Aware Quality Estimation (CSCA-QE)**.

---

## 2. Foundations of Neural Quality Estimation

### 2.1 COMET and Pretrained Encoders
COMET (Crosslingual Optimized Metric for Evaluation of Translation; Rei et al., 2020) revolutionized MT evaluation by shifting from n-gram matching metrics (BLEU, chrF) to neural estimators built upon pretrained cross-lingual language models like XLM-RoBERTa (Conneau et al., 2020). COMET maps the source sentence $s$, hypothesis $t$, and optionally reference $r$ into a dense cross-lingual embedding space:
$$h = [\mathbf{e}_s; \mathbf{e}_t; |\mathbf{e}_s - \mathbf{e}_t|; \mathbf{e}_s \odot \mathbf{e}_t]$$
and trains a feed-forward regression head using human Direct Assessment (DA) scores with Mean Squared Error (MSE) or Smooth L1 loss. While standard COMET requires references, its reference-free adaptation established the blueprint for neural QE.

### 2.2 COMETKiwi and WMT Quality Estimation
COMETKiwi (Rei et al., 2022) removed the reference dependency entirely, creating a unified supervised QE metric that dominated the WMT22 Quality Estimation Shared Task. COMETKiwi concatenates source and MT into a single sequence `[CLS] source [SEP] mt [SEP]` and extracts sentence-level pooled representations. The official checkpoint (`Unbabel/wmt22-cometkiwi-da`) relies on XLM-RoBERTa-large fine-tuned on aggregated WMT QE direct assessments.
Later iterations, including COMET-22 and CometKiwi-XL (3.5B parameters, InfoXLM-XL backbone), pushed segment-level correlations on high-resource European benchmarks but exhibited pronounced calibration degradation across typologically distinct language families.

### 2.3 xCOMET: Unifying MQM and Token-Level Error Attribution
xCOMET (Guerreiro et al., 2023) unified sentence-level direct assessment with Multidimensional Quality Metrics (MQM) error spans. xCOMET demonstrated that predicting both sentence quality and token error severities (minor, major, critical) produces more interpretable quality scores. However, xCOMET relies on massive model backbones (e.g., XLM-R XL / XXL, 3.5B to 10.7B parameters), rendering inference computationally prohibitive for edge deployments or low-resource research environments. Moreover, xCOMET treats sentence-level regression and token classification as loosely coupled heads without an explicit differentiable consistency regularizer enforcing mathematical agreement between granular token errors and holistic sentence scores.

### 2.4 OpenKiwi: Modular Multitask Architectures
OpenKiwi (Kepler et al., 2019) introduced an open-source framework supporting both predictor-estimator models and multitask architectures. OpenKiwi demonstrated that joint training on sentence-level HTER regression and word-level OK/BAD classification (using BiLSTMs or early multilingual BERT models) could improve feature sharing. However, OpenKiwi models lacked cross-signal consistency constraints, language-balanced ranking objectives, and uncertainty calibration mechanisms.

---

## 3. The IndicQE-APE Benchmark & Indic-Specific Challenges

### 3.1 Benchmark Characteristics (Kanojia et al., 2026)
The IndicQE-APE benchmark (Kanojia et al., WMT 2026 / arXiv:2608.16344) addresses the long-standing fragmentation of Indic QE and APE data by aggregating 126,754 instances across nine directional pairs (`en-hi`, `en-mr`, `en-ta`, `en-gu`, `en-te`, `en-ml`, `et-en`, `ne-en`, `si-en`).
The benchmark reveals several critical phenomena:
1. **The Cross-Lingual Calibration Failure:** In Table 8 of Kanojia et al. (2026), CometKiwi-XL achieves a within-language Pearson $r = 0.680$, yet its cross-lingual correlation plummets to $r = -0.21$. This severe negative cross-lingual agreement demonstrates that zero-shot neural QE metrics produce uncalibrated scalar offsets between different language pairs. A high score in English-Marathi does not equate to the same translation quality in English-Tamil.
2. **Signal Conflicts (`axis_a4`):** The benchmark identifies 1,320 challenge instances where holistic DA scores directly contradict token-level evidence (e.g. high sentence score despite dense word errors, or low score despite near-zero post-editing effort). Existing models degrade substantially on these conflict subsets.
3. **LLM Prompting Limitations:** Prompted LLMs (e.g., Llama-3.2-3B, BharatGPT-3B, tiny-aya-3.4B) suffer from severe format non-compliance, hallucinated scores, and low correlation ($r < 0.32$), while proprietary frontier models (GPT-5.5) remain opaque, slow, and expensive.

---

## 4. Key Methodological Components

### 4.1 Multitask Learning in Translation Quality Estimation
Multitask learning (MTL; Caruana, 1997) shares representations between related tasks to improve generalization. In QE, the standard multitask paradigm combines:
$$\mathcal{L}_{\text{MTL}} = \lambda_{\text{reg}} \mathcal{L}_{\text{reg}}(\hat{y}, y) + \lambda_{\text{tok}} \mathcal{L}_{\text{tok}}(\hat{\mathbf{z}}, \mathbf{z})$$
While MTL forces the encoder to encode both granular syntactic inaccuracies and global semantic fluency, standard MTL assumes naive parameter sharing. When sentence-level annotators disagree or when annotators penalize fluency over fidelity, negative gradient interference can occur between the regression head and the token-level classification head.

### 4.2 Cross-Signal Consistency Learning
In human evaluation, a sentence containing multiple critical word errors should logically receive a depressed holistic quality score. Conversely, a sentence without any identified errors should not receive a punitive score unless global semantic omission occurred.
Recent work in computer vision and explainable AI (e.g., Li et al., 2021; Ross et al., 2017) enforces self-consistency between token attributions and global classifications. In NLP, consistency regularization has been explored for NLI and QA, but has not been formalized as a differentiable, bidirectional loss between continuous DA regression and token error densities in multilingual QE.

### 4.3 Ranking-Based Quality Estimation
In many real-world MT deployment scenarios, the absolute scalar value of a QE score is less important than the relative ranking of translation hypotheses (e.g., selecting the best candidate from an n-best beam or triaging translations for human review). Pairwise margin ranking losses:
$$\mathcal{L}_{\text{rank}} = \max(0, - \text{sign}(y_i - y_j) \cdot (\hat{y}_i - \hat{y}_j) + \gamma)$$
penalize ordering violations. When applied naively to multilingual corpora, pairs drawn predominantly from high-resource language pairs can distort the feature space. Language-balanced ranking ensures that margin penalties are computed strictly within or balanced across language pairs, neutralizing cross-lingual mean offsets.

### 4.4 Uncertainty Estimation in Neural QE
Neural networks are notorious for being overconfident in incorrect predictions (Guo et al., 2017). In MT quality estimation, overconfident predictions on mistranslated text can have catastrophic consequences. Three primary paradigms exist for neural uncertainty estimation:
1. **Deep Ensembles (Lakshminarayanan et al., 2017):** Training $M$ distinct models with different initializations. High predictive performance, but $M \times$ training and inference compute.
2. **Monte Carlo Dropout (Gal & Ghahramani, 2016):** Retaining dropout at test time across $K$ stochastic forward passes:
   $$\hat{\sigma}^2_{\text{MC}} = \frac{1}{K} \sum_{k=1}^K (\hat{y}^{(k)} - \mu)^2$$
   Provides epistemic uncertainty without retraining.
3. **Heteroscedastic Regression (Kendall & Gal, 2017):** The regression head predicts both mean $\hat{\mu}_i$ and input-dependent variance $\hat{\sigma}^2_i$ via Gaussian negative log-likelihood:
   $$\mathcal{L}_{\text{hetero}} = \frac{1}{2} \exp(-s_i) (y_i - \hat{\mu}_i)^2 + \frac{1}{2} s_i, \quad s_i = \log \hat{\sigma}^2_i$$
   Directly captures aleatoric uncertainty arising from annotator disagreement.

---

## 5. Critical Distinction: Existing Work vs. Proposed Contribution

| System / Dimension | Shared Multilingual Encoder | Sentence DA Regression | Word-Level OK/BAD Head | Differentiable Cross-Signal Consistency | Language-Balanced Pairwise Ranking | Calibrated Uncertainty Output | Indic Multilingual Specialization |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **COMETKiwi (Rei et al., 2022)** | Yes | Yes | No | No | No | No | No |
| **xCOMET (Guerreiro et al., 2023)** | Yes (3.5B+) | Yes | Yes (MQM) | No | No | No | Partial |
| **OpenKiwi (Kepler et al., 2019)** | Yes / BiLSTM | Yes | Yes | No | No | No | No |
| **IndicQE-APE Baselines (Kanojia 2026)**| Zero-shot LLM/COMET| Zero-shot | No | No | No | No | Evaluated only |
| **Proposed CSCA-QE** | **Yes** | **Yes** | **Yes** | **Yes (Differentiable $\mathcal{L}_{\text{cons}}$)** | **Yes (Within-pair stratified $\mathcal{L}_{\text{rank}}$)** | **Yes (Heteroscedastic / MC-Dropout)** | **Yes (Joint Indic Training)** |

### Defensible Novelty Claim:
The proposed contribution does **not** claim to invent multitask learning or pretrained cross-lingual transformers. Rather, the novel contributions are:
1. **The Mathematical Formulation of Cross-Signal Consistency ($\mathcal{L}_{\text{cons}}$):** Formulating a bounded, differentiable consistency loss connecting expected token error density $\bar{p}_{\text{BAD}}$ with standardized sentence quality $\hat{y}$, penalizing model states that predict low word errors alongside catastrophic sentence scores (or vice-versa).
2. **Language-Balanced Pairwise Ranking ($\mathcal{L}_{\text{rank}}$):** Designing within-batch language-stratified ranking that directly tackles the severe negative cross-lingual correlation ($r = -0.21$) observed in zero-shot COMET baselines.
3. **Rigorous Uncertainty Calibration on Indic Benchmark:** Integrating heteroscedastic aleatoric modeling aligned with human annotator variance (`da_std`) to output reliable predictive confidence intervals.

