# Literature Review & Synthesis: Multilingual MT Quality Estimation

> **Integrity Note**: In accordance with Devil Mode Rule 7, every paper in [literature_database.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery/literature_database.csv) (21 verified core papers across Areas A–E) was retrieved and verified via web search in this session. We deliberately did **not** pad the database to 80–120 entries with unverified or memorized citations.

---

## 1. Evolution of Machine Translation Quality Estimation (Area A)
- **Predictor-Estimator & OpenKiwi (Kepler et al., ACL 2019)**: Standardized joint word-level (`OK/BAD`) and sentence-level (`HTER`) QE using bidirectional RNNs and transformers.
- **Cross-Lingual Transformers (TransQuest, Ranasinghe et al., COLING 2020; DirectQE, Cui et al., TACL 2021)**: Demonstrated that a single cross-lingual encoder (`XLM-R`) with concatenated `[CLS] src [SEP] mt` input (`MonoTransQuest`) or generator-detector pretraining (`DirectQE`) outperforms feature-engineered pipelines.
- **Unified Multitask SOTA (COMETKiwi, Rei et al., WMT 2022; xCOMET, Guerreiro et al., TACL 2024)**: Combined `InfoXLM-Large` (560M) or `XLM-R-XL/XXL` (3.5B–10.7B) with layer-wise scalar mixing, attention pooling, and joint word/MQM-span + sentence supervision.
- **LLM Evaluators (GEMBA, Kocmi & Federmann, EAMT 2023; WMT23/WMT24 Findings)**: GPT-4 prompting achieves strong system-level correlation, **but** WMT24 and IndicQE-APE demonstrate that smaller LLMs (<3.4B) fail at structured QE and specialized encoder models (`COMETKiwi`) remain more robust to entity/negation perturbations.

## 2. Cross-Lingual Generalization & Indic QE (Area B)
- **Direct Assessment & Z-Score Bias (WMT Shared Tasks)**: Rater severity and language-family difficulty shift raw DA distributions dramatically. Even after rater z-normalization, cross-lingual distribution shift persists when transferring from `en-X` to `X-en` directions.
- **IndicQE-APE (Surrey NLP, WMT @ EMNLP 2024)**: Unified 126,754 instances across 9 Indic directions (`en-hi`, `en-ta`, `en-te`, `en-ml`, `en-mr`, `en-gu`, `et-en`, `ne-en`, `si-en`). Key finding: *pooled language-pair evaluation degrades metrics trained on individual pairs, and segments with conflicting sentence/token signals are systematically mis-ranked.*

## 3. Fine-Grained Error Understanding & Spurious Biases (Area C)
- **Partial Input / Monolingual Fluency Bias (Behnke et al., ACL 2022; Contrastive QE, ACL 2022)**: Neural QE models often ignore the source sentence and score fluent-sounding translations highly even when they hallucinate or invert meaning. Contrastive training against fluent-but-unaligned negatives mitigates this shortcut.
- **Critical Errors, Hallucinations, & Omissions (HalOmi, Dale et al., EMNLP 2023; WCED, ACL 2024; OTTAWA, ACL 2024 Findings)**: Binary `OK/BAD` word tags conflate minor morphological edits with catastrophic meaning-destroying errors. Optimal Transport alignment (`OTTAWA`) and Word-level Critical Error Detection (`WCED`) isolate ungrounded/omitted tokens.

## 4. Uncertainty Quantification & Reliability (Area D)
- **Heuristic UQ (Glushkova et al., EMNLP Findings 2021)**: Introduced MC Dropout and Deep Ensembles to COMET, but Gaussian assumptions underestimate tail errors.
- **Conformalized MT Evaluation (Zerva & Martins, TACL 2024)**: Demonstrated that standard UQ under-covers true scores and exhibits subgroup bias across language pairs; introduced split and conditional conformal prediction for distribution-free finite-sample coverage guarantees.

## 5. Representation Geometry & Alternative Paradigms (Area E)
- **Multilingual Subspace Geometry & Isotropy (Chang et al., EMNLP 2022; Hämmerl et al., ACL/EMNLP 2023)**: Showed that multilingual encoders (`XLM-R`, `mBERT`) suffer from severe anisotropy and outlier dimensions, while mean-centering aligns languages onto shared language-neutral subspaces.
- **Adapter-Based Zero-Shot QE (ALOPE, 2024)**: Showed that full fine-tuning overfits seen language pairs, whereas parameter-efficient adapters preserve zero-shot transfer.
