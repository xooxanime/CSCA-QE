# Pipeline Audit: CSCA-QE v2.2 (`v22_exp1_attn_focal`)

## 1. Exact Architecture & Tensor Flow
Inspected directly from `experiments/csca_qe_v22/src/model_v22.py`, `src/tokenizer.py`, and `experiments/csca_qe_v22/src/train_v22.py`:

1. **Input Preprocessing & Tokenizer (`QETokenizer`)**:
   - Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (max length `128`, pad token id `1`).
   - Format: `[CLS] source_ids [SEP] mt_subword_ids [SEP]`, proportional truncation if `len(src) + len(mt) > 125`.
   - Language-pair identifiers: `en-gu`, `en-hi`, `en-ml`, `en-mr`, `en-ta`, `en-te` (seen in train/val); `et-en`, `ne-en`, `si-en` (unseen in train/val).
2. **Encoder (`self.encoder`)**:
   - `BertModel` (`MiniLM-L12`, 12 layers, 118M params) outputs `last_hidden_state` $\mathbf{H} \in \mathbb{R}^{B \times L \times 384}$.
3. **Exact Sentence Representation Used by the Regression Head**:
   - **NOT `[CLS]`!** `v22_exp1_attn_focal` uses `LightweightAttentionPooling` (`self.attn_pool`):
     $$\alpha = \text{softmax}\big(\text{masked\_fill}(\mathbf{w}^\top \mathbf{H},\, \neg\text{mask},\, -10^9)\big) \in \mathbb{R}^{B \times L \times 1}$$
     $$\mathbf{z} = \sum_{t=1}^L \alpha_t \mathbf{H}_t \in \mathbb{R}^{B \times 384}$$
   - This 384-dimensional attention-pooled vector $\mathbf{z}$ is the **exact input** to `self.regression_head`.
4. **Regression Head (`HeteroscedasticSentenceHead`)**:
   - `Dropout(0.1)` $\to$ `Linear(384, 192)` $\to$ `Tanh()` $\to$ `Linear(192, 2)`.
   - During inference (`model.eval()`), `mean_norm = sigmoid(out[:, 0])`, `score = 100.0 * mean_norm` $\in [0, 100]$.
5. **Checkpoints Verified**:
   - `experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s42_best.pt` (471.3 MB)
   - `experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s43_best.pt` (471.3 MB)
   - `experiments/csca_qe_v22/checkpoints/v22_exp1_attn_focal_s44_best.pt` (471.3 MB)

## 2. Compatibility of Representation Adaptation with the Trained Regression Head
Because `self.regression_head` is a **non-linear MLP** (`Linear(384,192) -> Tanh -> Linear(192,2)`) trained on un-centered MiniLM attention-pooled embeddings $\mathbf{z}_{\text{src}}$:
- **Invertible Source-Matched Alignment** (e.g., mapping target $\mathbf{z}_{\text{tgt}}$ to match $\boldsymbol{\mu}_{\text{src}}$ and $\boldsymbol{\Sigma}_{\text{src}}$ via $\tilde{\mathbf{z}}_{\text{tgt}} = \mathbf{A}(\mathbf{z}_{\text{tgt}} - \boldsymbol{\mu}_{\text{tgt}}) + \boldsymbol{\mu}_{\text{src}}$) **preserves the source-domain origin and scale expected by the regression head**!
- By contrast, **naive centering to zero ($\mathbf{z} - \boldsymbol{\mu}_{\text{tgt}}$ without adding $\boldsymbol{\mu}_{\text{src}}$)** or **unscaled whitening ($\boldsymbol{\Sigma}^{-1/2}(\mathbf{z}-\boldsymbol{\mu})$ without multiplying by $\boldsymbol{\Sigma}_{\text{src}}^{1/2}$)** shifts inputs out of the MLP's trained activation region and can break head calibration! We test both explicitly in our controlled experiments.
