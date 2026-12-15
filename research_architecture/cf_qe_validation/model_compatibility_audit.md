# Model Compatibility & Preprocessing Audit

| Model Family | Checkpoint | Tokenizer & Input Format | Max Length | Pooling & Head | Empty Source Behavior |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **A. MiniLM-L12 (`v22_exp1`)** | `v22_exp1_attn_focal_s{42,43,44}_best.pt` (118M) | `QETokenizer` (`paraphrase-multilingual-MiniLM-L12-v2`): `<s> src </s> mt </s>` | 128 | `LightweightAttentionPooling` + `HeteroscedasticSentenceHead` (`0–100`) | Valid: `<s> </s> mt </s>` |
| **B. E6 XLM-R-Base** | `e6_strong_backbone_best.pt` (278M) | `QETokenizer` (`FacebookAI/xlm-roberta-base`): `<s> src </s> mt </s>` | 128 | Attention-masked mean pooling + `HeteroscedasticRegressionHead` (`0–100`) | Valid: `<s> </s> mt </s>` |
| **C. COMETKiwi (`wmt22-cometkiwi-da`)** | `wmt22-cometkiwi-da/.../model.ckpt` (560M InfoXLM-Large) | `AutoTokenizer` (`microsoft/infoxlm-large`): `<s> mt </s></s> src </s>` (MT-first!) | 256 | 25-layer scalar mix + mean pooling + 3-layer `Tanh` estimator (`0–1` scale) | Valid: `<s> mt </s></s> </s>` |

**Key Compatibility Notes**:
1. **Token Order**: MiniLM and E6 encode `(source, mt)`, whereas COMETKiwi encodes `(mt, source)`. Both are handled via their native interfaces.
2. **Score Scale**: MiniLM and E6 output `[0, 100]` DA; COMETKiwi outputs `[0, 1]` scores (multiplied by `100.0` only when computing MAE/RMSE on the `0–100` scale; Pearson/Spearman are scale-invariant).
3. **All 3 architectures** cleanly accept empty source strings, `<mask>` tokens (`tokenizer.mask_token`), and neutral length placeholders (`"."`).
