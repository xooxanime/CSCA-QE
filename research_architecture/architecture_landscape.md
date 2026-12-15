# Architecture Landscape for Multilingual MT Quality Estimation

## A. Shared Encoder Architectures
- **Established**: `MonoTransQuest` (*Ranasinghe et al., COLING 2020*), `OpenKiwi` (*Kepler et al., ACL 2019*), `COMETKiwi` (*Rei et al., WMT 2022*), `xCOMET` (*Guerreiro et al., TACL 2024*). Concatenate `[CLS] src [SEP] mt`, pool encoder states for sentence DA, and classify token states for `OK/BAD` or MQM spans.
- **Unresolved**: Severe target-fluency shortcut (*Behnke et al., ACL 2022*); 560M–10.7B parameter requirement for strong zero-shot transfer.

## B. Cross-Signal Architectures
- **Established**: Two-stage curriculum learning (`xCOMET`, 2024); multi-task word + sentence heads (`COMETKiwi`, 2022).
- **Unresolved**: `IndicQE-APE` (2024) and our audit show segment/token signal conflicts (`r = -0.133`), and naive bidirectional consistency collapses token recall.

## C. Source-Conditioned Architectures
- **Established**: `SiameseTransQuest` (*Ranasinghe et al., 2020*), `OTTAWA` (*ACL 2024 Findings*, Optimal Transport word alignment for hallucinations/omissions), `Contrastive QE` (*ACL 2022*, fluent negatives).
- **Unresolved**: Explicit architectural separation between **source-grounded adequacy** and **target-only fluency** inside compact encoders.

## D. Multilingual & Direction-Aware Architectures
- **Established**: Adapter-based QE (`IST-Unbabel WMT21`, `ALOPE 2024`), Mixture-of-Linguistic-Experts adapters (`EMNLP Findings`), `Chang et al.` (2022) & `Hämmerl et al.` (2023) subspace geometry.
- **Unresolved**: Zero-shot `en-X` $\to$ `X-en` score-scale shift (`ne-en` MAE `39.6–46.0`) when direction identity dominates pooled representations (`90.08%` linear separability).

## E. Reliability Architectures
- **Established**: `Glushkova et al.` (EMNLP 2021, MCD/Deep Ensembles), `Zerva et al.` (EMNLP 2022, uncertainty disentanglement), `Zerva & Martins` (TACL 2024, split & conditional conformal prediction).
- **Unresolved**: Distribution-free uncertainty under cross-lingual covariate/label shift without target-direction calibration labels.

## F. Contextual & Document-Level Architectures
- **Established**: `Scarton & Specia` (document-level QE), `Haq et al.` (WMT, long-context COMET), `Herold & Ney` (long-context MT).
- **Unresolved**: Cross-sentence error propagation in low-resource Indic benchmarks (which remain sentence-level).

## G. Alternative Paradigms
- **Established in adjacent NLP**: Causal Representation Learning (`Schölkopf et al.`), Information Bottleneck (`Tishby`), Structural Causal Models for debiasing.
- **Unresolved in QE**: Architectural structural causal factorization separating **target fluency**, **source-target alignment residual**, and **direction prior** without needing 3B+ parameters.
