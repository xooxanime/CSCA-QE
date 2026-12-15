# Unsolved Field Gaps & 15 Novelty Candidates

## Part A: Major Unsolved Gaps in Multilingual MT QE

| # | Unresolved Research Question | Evidence & Category | Why Existing Solutions Fail |
| :-: | :--- | :--- | :--- |
| **G1** | How do we calibrate QE scores across **unseen reverse language directions (`en-X` → `X-en`)** when target-direction quality distributions shift by 25–40 DA points? | **Experimentally Demonstrated** (`IndicQE-APE`, `WMT23`, our `ne-en`/`si-en` audit: MAE `39.6–46.0`) | Rater z-normalization requires target-direction labels; global affine calibration cannot fix direction-dependent offset. |
| **G2** | How can QE models **disentangle monolingual target fluency from true source-grounded adequacy** in low-resource/unseen pairs? | **Experimentally Demonstrated** (`Behnke et al. 2022`, `Contrastive QE 2022`, `WMT24`) | Multilingual encoders pretrained on MLM default to target fluency when cross-lingual alignment is weak. |
| **G3** | Why do **binary `OK/BAD` token tags** correlate poorly with human sentence DA (`r = -0.133` in IndicQE train, `-0.039` in `en-ta`) and how should token errors inform sentence quality? | **Experimentally Demonstrated** (`IndicQE-APE` signal-conflict finding + our parquet audit; `WCED 2024`; `HalOmi 2023`) | Binary tags treat minor inflectional edits identically to catastrophic omissions/negations. |
| **G4** | How do we provide **distribution-free uncertainty guarantees under cross-lingual distribution shift** (when calibration and test directions differ)? | **Acknowledged Limitation** (`Glushkova et al. 2021`, `Zerva & Martins TACL 2024`) | Standard split conformal prediction assumes exchangeability, which breaks on `en-X` → `X-en` shift (our NLL cov = `0.668`). |
| **G5** | Can **100M-scale CPU-feasible QE models** detect critical semantic errors (entities, numbers, negations) in agglutinative Indic languages without 560M–10B backbones? | **Untested Assumption / Benchmark Gap** (`WMT24`, `xCOMET`, `IndicQE-APE`) | SOTA relies on 560M (`COMETKiwi`) or 3.5B–10.7B (`xCOMET`) encoders; small models (<3.4B) fail prompting. |

---

## Part B: 15 Genuinely Distinct Novelty Candidates

### Candidate 1: **Post-Edit-Derived Error Severity Supervision (Replacing Binary OK/BAD Density)**
- **Research Question**: Can deriving continuous token-level severity weights from `human_ter` / post-edit Levenshtein-semantic distance resolve the `r = -0.133` mismatch between binary `OK/BAD` tags and sentence DA?
- **Core Hypothesis**: Weighting `BAD` tokens by their semantic impact on the post-edit (e.g., content/entity/negation replacement vs. minor function/morphology edit) aligns token supervision with sentence DA.
- **Closest Literature**: `OpenKiwi` (2019), `xCOMET` (2024, uses MQM severity), `WCED` (2024), `HalOmi` (2023), `IndicQE-APE` (2024).
- **Exact Technical Difference**: Uses IndicQE-APE's paired `post_edit` + `wtag` to compute token-level semantic severity *without* needing expensive MQM span annotations.
- **Falsification**: Fails if severity-weighted token density does not correlate significantly better with `da_mean` than binary `bad_ratio` (`r = -0.133`), or fails to improve sentence/token metrics.

### Candidate 2: **Subspace Mean-Centering & Outlier-Dimension Whitening for Zero-Shot `X-en` Calibration**
- **Research Question**: Does removing language-sensitive axes and anisotropic outlier dimensions in MiniLM-L12 eliminate the 25–40 point score offset on unseen `ne-en`/`si-en` pairs?
- **Core Hypothesis**: Unseen `X-en` pairs sit in a shifted affine subspace of MiniLM-L12; unsupervised mean-centering/whitening using unlabeled `(src, mt)` batches aligns `X-en` representations onto the `en-X` quality manifold.
- **Closest Literature**: `Chang et al.` (EMNLP 2022), `Hämmerl et al.` (ACL 2023), `TransQuest` (2020), `IndicQE-APE` (2024), `ALOPE` (2024).
- **Exact Technical Difference**: Applies unsupervised test-batch subspace whitening/mean-centering specifically to QE regression representations before the linear head.
- **Falsification**: Fails if `Cross-Lingual r` and `ne-en`/`si-en` MAE do not improve over `v22_exp1` (`MAE = 39.55 / 29.37`).

### Candidate 3: **Causal Source-Necessity Regularization (Anti-Fluency-Shortcut Training)**
- **Research Question**: Can penalizing prediction invariance when the source sentence is replaced by a mismatched/corrupted source eliminate target-fluency shortcuts?
- **Core Hypothesis**: A true QE model must satisfy $\hat{y}(\text{src}, \text{mt}) - \hat{y}(\text{src}_{\text{foil}}, \text{mt}) \ge \Delta$; enforcing this counterfactual margin forces reliance on bilingual alignment.
- **Closest Literature**: `Behnke et al.` (ACL 2022), `Contrastive QE` (ACL 2022), `HalOmi` (2023), `WMT24` perturbation tests, `COMETKiwi` (2022).
- **Exact Technical Difference**: Targets **source-side counterfactuals** (holding fluent `mt` fixed while swapping/perturbing `src`) rather than target-side noise.
- **Falsification**: Fails if source-ablation sensitivity improves without improving real-world `ne-en`/`si-en` or challenge correlation.

### Candidate 4: **Shift-Aware Weighted Conformal Prediction for Multilingual QE**
- **Research Question**: Can covariate-shift-weighted conformal prediction (weighting calibration residuals by embedding-space density ratio $w(x)$) restore 90% coverage on unseen `X-en` pairs?
- **Core Hypothesis**: Standard split CP fails on `en-X` → `X-en` shift (`cov = 0.668`); weighting calibration scores by OOD distance to `train`/`val` restores valid intervals.
- **Closest Literature**: `Zerva & Martins` (TACL 2024), `Glushkova et al.` (EMNLP 2021), `Tibshirani et al.` (NeurIPS 2019, Weighted CP), `IndicQE-APE` (2024), `WMT24`.
- **Exact Technical Difference**: Extends Zerva & Martins' in-distribution CP to **unseen-direction covariate shift** in Indic QE.
- **Falsification**: Fails if weighted CP produces trivially wide intervals (e.g., width > 70 DA points) or still under-covers `ne-en`.

### Candidate 5: **Information-Bottleneck Disentanglement of Bilingual Adequacy vs. Monolingual Fluency**
- **Research Question**: Can an information bottleneck separating source-target cross-attention features from target-only features isolate adequacy from fluency?
- **Closest Literature**: `Behnke et al.` (2022), `Contrastive QE` (2022), `TransQuest` (2020), `Fomicheva et al.` (2020), `DirectQE` (2021).
- **Falsification**: Fails if MiniLM-L12 lacks sufficient capacity to disentangle both factors cleanly.

### Candidate 6: **Optimal-Transport Word-Alignment Bottleneck for Indic Token Error Detection**
- **Research Question**: Does computing explicit Sinkhorn Optimal Transport alignment between source and MT subwords improve Indic `OK/BAD` AUROC (`0.55` → `>0.65`)?
- **Closest Literature**: `OTTAWA` (ACL 2024 Findings), `HalOmi` (2023), `WCED` (2024), `OpenKiwi` (2019), `COMETKiwi` (2022).
- **Falsification**: Fails if MiniLM-L12 token embeddings are too anisotropic for OT alignment to beat `AUROC = 0.577`.

### Candidate 7: **Unsupervised Test-Time Calibration via Target-Language Prior Anchoring**
- **Research Question**: Can estimating an unsupervised quality prior from round-trip semantic similarity / NMT entropy on unlabeled test batches fix the 40-point `ne-en` offset?
- **Closest Literature**: `Fomicheva et al.` (2020), `QuestEval` (2021), `IndicQE-APE` (2024), `WMT23`, `WMT24`.
- **Falsification**: Fails if unsupervised priors correlate poorly with `ne-en` true mean (`36.4`).

### Candidate 8: **Counterfactual Critical-Error Perturbation Curriculum (Negation, Numerals, Entities)**
- **Research Question**: Does augmenting `train.parquet` with targeted Indic-English entity/number/negation swaps improve both critical error sensitivity and token AUROC?
- **Closest Literature**: `WMT24` perturbation suite, `xCOMET` (2024), `DirectQE` (2021), `HalOmi` (2023), `WCED` (2024).
- **Falsification**: Fails if synthetic perturbations hurt natural DA correlation.

### Candidate 9: **Direction-Invariant Meta-Learning (Reptile/MAML) Across `en-X` Pairs**
- **Research Question**: Does episodic meta-learning across the 6 `en-X` pairs learn a direction-agnostic initialization that adapts faster to unseen `X-en`?
- **Closest Literature**: `TransQuest` (2020), `ALOPE` (2024), `WMT23`, `IndicQE-APE` (2024), `DirectQE` (2021).
- **Falsification**: Fails if all 6 training pairs share `en` as source, preventing meta-learning from seeing `X-en` dynamics.

### Candidate 10: **Disagreement-Driven Active Learning for Low-Resource Indic QE**
- **Research Question**: Can querying human labels on samples with maximum disagreement between sentence DA and token error density cut annotation cost by 50%?
- **Closest Literature**: `IndicQE-APE` (2024), `Glushkova et al.` (2021), `Zerva & Martins` (2024), `OpenKiwi` (2019), `WMT23`.
- **Falsification**: Fails if signal disagreement is mostly annotation noise (as in `en-te`).

### Candidate 11: **Integrated-Gradient Token Attribution Consistency (Replacing Density Sqrt)**
- **Research Question**: Should sentence-token consistency align *attribution-weighted* token errors (tokens the sentence head actually attends to) rather than uniform/confidence-weighted density?
- **Closest Literature**: `xCOMET` (2024), `WCED` (2024), `Behnke et al.` (2022), `COMETKiwi` (2022), `IndicQE-APE` (2024).
- **Falsification**: Fails if attention/gradient attributions on MiniLM-L12 are noisy (`AUROC < 0.58`).

### Candidate 12: **Latent-Variable Multi-Signal Fusion (DA + TER + WTAG + MQM via Weak Supervision)**
- **Research Question**: Since 60% of `train.parquet` lacks joint `da_mean + wtag`, can latent-variable generative label modeling unify all 4 IndicQE-APE signals (`da_mean`, `human_ter`, `wtag`, `mqm_score`)?
- **Closest Literature**: `IndicQE-APE` (2024), `OpenKiwi` (2019), `DirectQE` (2021), `xCOMET` (2024), `COMETKiwi` (2022).
- **Falsification**: Fails if `human_ter`/`mqm_score` coverage in `train.parquet` is too sparse.

### Candidate 13: **Cross-Lingual Contrastive Hard-Negative Mining via Back-Translation**
- **Research Question**: Does InfoNCE contrasting true `(src, post_edit)` against `(src, mt)` and `(src, corrupted_mt)` improve representation quality in MiniLM-L12?
- **Closest Literature**: `Contrastive QE` (ACL 2022), `DirectQE` (2021), `Behnke et al.` (2022), `xCOMET` (2024), `TransQuest` (2020).
- **Falsification**: High overlap with `Contrastive QE` (2022) unless specifically tailored to post-edit pairs.

### Candidate 14: **Rank-Preserving Ordinal Regression + Isotonic Calibration for Multi-Pair Pooling**
- **Research Question**: Does replacing continuous DA regression with pairwise/listwise ordinal ranking + validation isotonic calibration improve pooled and macro Spearman?
- **Closest Literature**: `WMT` z-score calibration, `TransQuest` (2020), `COMETKiwi` (2022), `IndicQE-APE` (2024), `Zerva & Martins` (2024).
- **Falsification**: Still cannot fix cross-pair mean offset on unseen `X-en` without target priors.

### Candidate 15: **Mechanistic Circuit Localization of Fluency Shortcuts vs. Alignment Heads**
- **Research Question**: Can activation patching on MiniLM-L12 identify specific attention heads responsible for target-fluency shortcuts vs. cross-lingual error detection?
- **Closest Literature**: `Behnke et al.` (2022), `Chang et al.` (2022), `Hämmerl et al.` (2023), `Contrastive QE` (2022), `WMT24`.
- **Falsification**: Purely diagnostic; unclear if pruning/patching MiniLM-L12 improves QE accuracy enough to justify a standalone paper.
