# IndicQE-APE Benchmark Audit

## 1. Benchmark Identification and Publication Status
- **Official Title:** *IndicQE-APE: A Benchmark for Quality Estimation and Automatic Post-Editing for Indic Languages*
- **Authors:** Diptesh Kanojia, Archchana Sindhujan, Sourabh Deoghare, Daria Sokova, Shenbin Qian, Girish A. Koushik, Tharindu Ranasinghe, Constantin Orăsan, Chrysoula Zerva, Ricardo Rei, Frederic Blain, André F. T. Martins, Marco Turchi, Matteo Negri, Anoop Kunchukuttan, Mitesh M. Khapra, and Pushpak Bhattacharyya.
- **Affiliations:** University of Surrey, IIT Bombay, University of Oslo, Lancaster University, Instituto Superior Técnico (IST Lisbon), Unbabel, Fondazione Bruno Kessler (FBK), AI4Bharat / IIT Madras.
- **Publication Venue:** Proceedings of the Conference on Machine Translation (WMT 2026, co-located with EMNLP 2026).
- **arXiv Identifier:** `arXiv:2608.16344` [cs.CL]
- **Hugging Face Hub:** `surrey-nlp/IndicQE-APE`
- **Official Code Repository:** `https://github.com/surrey-nlp/IndicQE-APE`
- **Publication Status:** Peer-reviewed and published; public access repository and dataset live on Hugging Face Datasets.

---

## 2. Benchmark Scale and Language Coverage
The benchmark standardizes and consolidates the WMT 2020–2024 QE and APE shared tasks with an extended English-Malayalam resource, totaling **126,754 instances** across **9 directional language pairs**:

| Pair | Direction | Total Instances | DA Scores | Human Post-Edits | Word Tags (wtag) | Error Explanations | MQM Layer |
|:---|:---:|---:|---:|---:|---:|---:|---:|
| **en-hi** | English → Hindi | 21,092 | 15,102 | 9,983 | 9,982 | 1,999 | 2,327 |
| **en-mr** | English → Marathi | 30,746 | 28,999 | 22,189 | 22,190 | 5,000 | 0 |
| **en-ta** | English → Tamil | 16,262 | 8,790 | 10,838 | 10,838 | 2,645 | 0 |
| **en-gu** | English → Gujarati | 9,109 | 9,109 | 0 | 0 | 0 | 0 |
| **en-te** | English → Telugu | 13,157 | 13,157 | 0 | 0 | 0 | 0 |
| **en-ml** | English → Malayalam | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 0 |
| **et-en** | Estonian → English | 9,000 | 9,000 | 9,000 | 9,000 | 0 | 0 |
| **ne-en** | Nepali → English | 8,649 | 8,649 | 8,332 | 8,612 | 0 | 0 |
| **si-en** | Sinhala → English | 8,739 | 8,739 | 3,487 | 8,679 | 0 | 0 |
| **Total**| — | **126,754** | **111,545** | **73,829** | **79,301** | **19,644** | **4,490** |

*Note on language pairs:*
- 6 pairs are **English-to-Indic** (`en-hi`, `en-mr`, `en-ta`, `en-gu`, `en-te`, `en-ml`), representing both Indo-Aryan (Hindi, Marathi, Gujarati) and Dravidian (Tamil, Telugu, Malayalam) language families.
- 3 pairs are from MLQE-PE representing low-resource pairs into English: Nepali-English (`ne-en`), Sinhala-English (`si-en`), and Estonian-English (`et-en`).
- `en-gu` and `en-te` originate from WMT 2023/2024 and carry Direct Assessment scores alone.
- `en-hi`, `en-mr`, `en-ta`, `en-ml` carry multi-label aligned supervision (Direct Assessment, Post-Edits, Word-level OK/BAD tags).

---

## 3. Available Fields and Annotation Formats
Each instance in `surrey-nlp/IndicQE-APE` contains 48 metadata, text, and label fields:

1. **Textual inputs:**
   - `source`: Source language segment (e.g. English).
   - `mt`: Machine translation hypothesis produced by MT system under evaluation.
   - `post_edit`: Human post-edited gold standard (where available).
   - `reference`: Human reference translation (rare, mostly null for QE).

2. **Sentence-level Quality (Direct Assessment):**
   - `da_mean`: Continuous human direct assessment quality score in range $[0, 100]$.
   - `da_scores`: JSON list of raw annotator ratings (typically 3 annotators per segment).
   - `da_std`: Standard deviation among annotators (captures annotator ambiguity/uncertainty).
   - `da_z_mean`: Standardized direct assessment score (z-score normalized within annotator/batch).

3. **Token-level Error Annotations:**
   - `mt_tokens`: JSON-encoded list of tokens corresponding to MT words plus `<EOS>` token.
   - `wtag`: String of whitespace-separated binary labels: `OK` or `BAD` for each word token.
   - `wtag_provenance`: Origin of word tag (`annotated` vs `derived` from HTER alignment).
   - `has_wtag`: Boolean flag indicating token-level supervision availability.

4. **Multi-Task & Explainability Fields:**
   - `human_ter`: Token-level Translation Error Rate ($HTER$) calculated against human post-edit.
   - `tqr`: Translation Quality Remark (human descriptive feedback).
   - `synthetic_description`: LLM-generated error critique.
   - `mqm_spans`: MQM error typology spans (specific to `en-hi`).

5. **Difficulty Axes (Test Stratification):**
   - `axis_a1` (Annotator disagreement): Annotator standard deviation in top quartile with DA mean $\in [35, 75]$.
   - `axis_a2` (High edit effort): MT $\to$ PE token TER in top quartile.
   - `axis_a3` (High word error density): BAD-tag density in top quartile or critical error types.
   - `axis_a4` (Signal conflict): Holistic DA score contradicts token error evidence (e.g., DA score $>0.5\sigma$ above mean despite dense errors, or DA $<30\%$ despite minimal editing).
   - `n_axes`: Total number of active difficulty axes ($0$ to $4$).

---

## 4. Official Splits and Configurations
The dataset provides pre-defined configurations matching Hugging Face `load_dataset("surrey-nlp/IndicQE-APE", config)`:
- `all`: English $\to$ Indic pairs only (87,253 train, 3,081 val, 10,032 test).
- `full`: All 9 pairs (107,641 train, 6,081 val, 13,032 test).
- `qe-da`: English $\to$ Indic pairs carrying DA scores (72,806 train, 3,050 val, 9,730 test).
- `word-qe`: Word-level OK/BAD tag instances (65,241 train, 4,553 val, 9,507 test).
- `ape`: Post-edited pairs (61,032 train, 3,937 val, 8,860 test).
- `challenge`: Curated test set of 13,032 segments annotated across all 4 difficulty axes.

---

## 5. Licensing and Usage Rights
- **WMT Indic and Malayalam Subsets:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **MLQE-PE Subsets (`ne-en`, `si-en`, `et-en`):** Creative Commons Public Domain Dedication (**CC0 1.0**).
- **Consolidated Benchmark License:** Under CC BY 4.0 terms.
- **Permitted Usage:** Academic and commercial research, model benchmarking, publication of derived models.

---

## 6. Audit of Inaccessible / High-Compute Resources
- **Large Pretrained LLM Checkpoints (e.g. GPT-5.5, aya-expanse-32B, CometKiwi-XL 3.5B):**
  - GPT-5.5 is closed-source and accessible only via proprietary commercial APIs.
  - 32B and 3.5B parameter models require multi-GPU nodes (24GB–80GB VRAM) not feasible on single-node CPU execution.
- **Target Practical Architecture:**
  - Lightweight, highly effective multilingual encoders (such as `xlm-roberta-base` or `distilbert-base-multilingual-cased` / InfoXLM) that can run reproducible training, loss ablation, validation, and testing on accessible hardware while validating the novel CSCA-QE architectural modules.

