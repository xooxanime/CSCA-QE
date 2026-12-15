# Systematic Literature Review — Multilingual MT QE, Language Bias, Conditional Reliability, and Evidence Sufficiency

Full structured metadata (14 fields per paper) for all surveyed works is recorded in [literature_database.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_discovery_v4/literature_database.csv).

---

## 1. Machine Translation Quality Estimation (QE) & Indic MT Evaluation

Neural QE evolved from predictor-estimator pipelines (**OpenKiwi**, Kepler et al., ACL 2019; **DirectQE**, Cui et al., AAAI 2021) to end-to-end multilingual cross-encoders (**TransQuest**, Ranasinghe et al., COLING 2020; **COMET**, Rei et al., EMNLP 2020; **UniTE**, Wan et al., ACL 2022). Current state-of-the-art reference-free systems—**CometKiwi** (Rei et al., WMT 2022; **Scaling CometKiwi**, Rei et al., WMT 2023) and **xCOMET** (Guerreiro et al., TACL 2024)—rely on large InfoXLM / XLM-R-XL/XXL backbones with scalar layer mixing and multitask sentence + word/span-level supervision.

However, **WMT 2023** (Blain et al., WMT 2023), **WMT 2024** (Zerva et al., WMT 2024), and **IndicQE-APE** (Kanojia et al., 2026) consistently show that:
1. Low-resource Indic pairs (`en-hi/ta/te/gu/mr/ml`) and zero-shot directions lag severely behind high-resource European pairs.
2. Both encoder QE models and LLM evaluators (**Fernandes et al., WMT 2023**) fail under entity, numeric, idiomatic, and omission perturbations (**Zerva et al., WMT 2024**; **Guerreiro et al., EACL 2023**).
3. As **Fomicheva & Specia (2019)** warned, pooled Pearson correlation across language pairs with different DA distributions distorts model quality compared to within-language-pair correlation and calibration.

---

## 2. Research Question A — Quality vs. Language Identity

Multilingual encoders (**mBERT**, **XLM-R**, Conneau et al., ACL 2020; **InfoXLM**, Chi et al., NAACL 2021; **MiniLM**, Wang et al., NeurIPS 2020) exhibit strong language-specific subspaces (**Pires et al., ACL 2019**; **Libovický et al., EMNLP 2020**) and degraded representations for low-resource scripts (**Wu & Dredze, 2020**; **IndicTrans2**, Gala et al., TMLR 2023).

Three families of solutions exist, each with critical limitations for QE:
1. **Adversarial / Nullspace Erasure (DANN, Ganin et al., JMLR 2016; INLP, Ravfogel et al., ACL 2020; LEACE, Belrose et al., NeurIPS 2023):** **Zhao et al. (ICML 2019)** proved a fundamental impossibility bound: when label marginals $P(Y \mid g)$ differ across groups $g$ (as in our data: `en-X` DA mean `70.09` vs `X-en` DA mean `47.20`), forcing representation invariance $P(Z \mid g)$ **increases target error**. Furthermore, **Locatello et al. (ICML 2019)** proved unsupervised disentanglement is impossible without explicit structural inductive bias.
2. **Group-Robust Optimization (GroupDRO, Sagawa et al., ICLR 2020; IRM, Arjovsky et al., 2019):** GroupDRO improves worst-group performance over *known* training groups, but cannot calibrate or adapt to **unseen test language pairs (`X-en`)** without target-group labels.
3. **Modular Language/Task Adapters (MAD-X, Pfeiffer et al., EMNLP 2020; Kudugunta et al., EMNLP 2021):** Decouple language modeling from task heads, but require unlabeled target-language adapter training and do not model conditional reliability or evidence sufficiency.
4. **Partial-Input Bias Mitigation (Behnke, Fomicheva, & Specia, ACL 2022):** Showed that QE models suffer from partial-input target-fluency bias and that an auxiliary semantic-divergence task outperforms adversarial GRL—yet did not address language-pair conditional calibration or abstention.

---

## 3. Research Question B — Conditional Prediction Reliability

Uncertainty quantification in deep learning spans **MC Dropout** (Gal & Ghahramani, ICML 2016), **Deep Ensembles** (Lakshminarayanan et al., NeurIPS 2017), **Temperature Scaling** (Guo et al., ICML 2017), **Calibrated Regression** (Kuleshov et al., ICML 2018), **SNGP** (Liu et al., NeurIPS 2020), and **Deep Evidential Regression** (Amini et al., NeurIPS 2020; Sensoy et al., NeurIPS 2018). **Ovadia et al. (NeurIPS 2019)** demonstrated that post-hoc calibration breaks under dataset shift.

In MT evaluation/QE, **Glushkova et al. (EMNLP 2021)** and **Zerva et al. (EMNLP 2022)** introduced MCD, Deep Ensembles, and heteroscedastic uncertainty, while **Zerva & Martins (TACL 2024)** applied **Conformal Prediction** (**Romano et al., NeurIPS 2019**; **Angelopoulos et al., ICLR 2024**) to MT evaluation. However, **Vovk et al. (2005)** (Mondrian conformal), **Barber et al. (2023)**, and **Gibbs et al. (2025)** highlight a sharp barrier:
- **Marginal conformal prediction fails on shifted/unseen language subgroups.**
- **Mondrian conformal prediction requires labeled calibration data from every test group**—impossible for zero-shot `X-en` directions!
- Meanwhile, **Selective Prediction** (**Geifman & El-Yaniv, NeurIPS 2017, ICML 2019**; **Cortes et al., 2016**; **Kamath et al., ACL 2020**; **Xin et al., ACL 2021**) optimizes risk-coverage (`AURC`), yet standard confidence/variance heads become **confident when wrong** under unseen-group shift (confirmed in our Experiment B: `v22_exp2` has `Unc_Err_Spearman = -0.0933` on `X-en`).

---

## 4. Research Question C — Evidence Sufficiency

Theoretical foundations for sufficiency come from **Information Bottleneck** (Tishby et al., 1999; **Deep VIB**, Alemi et al., ICLR 2017) and **$\mathcal{V}$-Usable Information** (**Xu et al., ICLR 2020**; **Pointwise $\mathcal{V}$-Information / PVI**, Ethayarajh et al., ICML 2022), which measures how much usable predictive evidence an input $x$ provides relative to an uninformative baseline $\emptyset$. Crucially, PVI requires the ground-truth label $Y$ and cannot run directly at test time.

In NLP/MT, **Rationalizing Neural Predictions** (Lei et al., EMNLP 2016), **BERTScore** (Zhang et al., ICLR 2020), **SIM** (Wieting et al., ACL 2019), **Hallucination Detection** (Guerreiro et al., EACL 2023), and **Abstention in VQA** (Whitehead et al., ECCV 2022) show that token-level semantic coverage and source-target alignment are essential to detect omissions and hallucinations. Yet **no existing QE architecture computes a test-time, source-target evidence sufficiency signal** that distinguishes *"this translation has low/high quality"* from *"the model lacks sufficient cross-lingual alignment evidence to judge this pair reliably"* (confirmed in our Experiment C, where deleting 50%–100% of the source *decreases* predicted uncertainty).
