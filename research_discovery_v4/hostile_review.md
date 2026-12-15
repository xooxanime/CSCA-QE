# Hostile Peer Review (Section 15 — Four Independent Reviewers)

Target under review: **`BICAS-QE`** (Rank #1) and the **Conditional Reliability + Evidence Sufficiency** research program.

---

## Reviewer 1 — Architecture Researcher
> *"Attempt to prove that the proposal is a rearrangement of existing components."*

**Objections:**
1. **Cross-Attention + Pooling is Standard:** Computing $A = \text{softmax}(Q K^T / \sqrt{d})$ between source and MT tokens is standard cross-attention; extracting $\max_j \tilde{A}_{ij}$ is just a differentiable version of BERTScore (Zhang et al., ICLR 2020).
2. **Uncertainty Scaling by $S(x)$ is Ad-Hoc:** Dividing $\text{Softplus}(g_\sigma(z))$ by $S(x) + \epsilon$ is an architectural heuristic rather than a principled probabilistic model (unlike Gaussian Processes or Evidential priors).
3. **Self-Supervised Counterfactual Loss is Just Data Augmentation:** Training $S(x)$ on synthetic source-omission/shuffle pairs resembles Behnke et al. (ACL 2022)'s augmented semantic-divergence task.

**Mandatory Response / Required Proof:**
- We must NOT claim cross-attention itself is novel. The structural distinction is the **test-time coupling** of bidirectional alignment residuals ($u_{\text{omit}}, u_{\text{add}}, H(A)$) into an explicit **sufficiency bottleneck** $S(x)$ that governs conditional reliability and abstention—validated by showing `BICAS-QE` outperforms both `COMETKiwi/MiniLM + SNGP` and `Behnke et al. (2022)` on `X-en AURC` and `Exp C` monotonicity.

---

## Reviewer 2 — Machine Translation QE Researcher
> *"Attempt to prove that the research problem has already been solved."*

**Objections:**
1. **COMETKiwi Already Achieves `r = 0.6785` (`Unseen_r = 0.8060`) on `Probe300`!** Look at your own `cf_qe_validation` results: the "catastrophic failure" on `X-en` happens on a 118M `MiniLM-L12` model trained on only 2.4k `en-X` examples. Why not just use `COMETKiwi` or `xCOMET`?
2. **xCOMET (Guerreiro et al., TACL 2024) Already Models Fine-Grained Error Spans:** Span-level MQM detection already localizes omissions and additions.
3. **Zerva & Martins (TACL 2024) Already Conformalized MT Evaluation:** Conditional uncertainty for MT metrics already exists.

**Mandatory Response / Required Proof:**
- Acknowledge candidly that **point-estimate adequacy** improves massively with scale (`COMETKiwi 560M` beats `MiniLM 118M`).
- However, **conditional reliability and evidence-sufficiency abstention are NOT solved even in WMT24**: (a) `COMETKiwi` has no test-time abstention/sufficiency gate (`MAE = 15.40` overall, `21.28` on `en-ml`) and costs 5×–25× more than compact encoders (`118M` MiniLM / `278M` XLM-R); (b) Zerva & Martins (2024) showed Mondrian conformalization needs target-LP calibration labels, which **do not exist** for zero-shot `X-en`; (c) WMT24 QE findings (Zerva et al., 2024) confirmed even top systems fail silently on perturbations.

---

## Reviewer 3 — Statistical Researcher
> *"Attempt to prove that the experiments cannot support the claimed conclusions."*

**Objections:**
1. **Confounding Synthetic Degradations with Natural Errors:** If `BICAS-QE` is trained on synthetic source omissions (`50%`, `100%`, shuffle) to make $S(x)$ drop, then testing $S(x)$ on `Exp C` (the same synthetic perturbations!) is **circular**—it only proves the model learned the synthetic perturbation detector, not that $S(x)$ predicts *natural* translation error on unseen `X-en`!
2. **Within-Group vs. Between-Group Reliability:** In `Exp B`, `E5_Uncertainty` achieved `Overall Unc_Err_Spearman = +0.1937` but negative/near-zero within-LP correlation (`en-te: -0.3022`, `ne-en: -0.0096`). If `BICAS-QE` only improves overall `AURC` by assigning higher uncertainty to all `X-en` examples uniformly (acting as a binary `en-X` vs `X-en` detector), it has **not** solved conditional reliability within groups!
3. **Finite-Sample & Multiple-Comparison Risk:** Testing across 9 LPs and multiple metrics requires paired bootstrap CIs and Holm-Bonferroni correction.

**Mandatory Response / Required Proof:**
- **Strict Non-Circularity Rule:** `BICAS-QE` must be evaluated on **natural, unperturbed `Full2443` (`X-en`)** using **within-group `Unc_Err_Spearman` and `Excess_AURC`**, not just overall `AURC` or synthetic `Exp C` alone!
- Must compare against a **trivial `LP-OOD` baseline** (e.g., Mahalanobis distance to `en-X`) to prove $S(x)$ provides reliability signal *beyond* merely detecting unseen scripts.

---

## Reviewer 4 — Multilingual NLP Researcher
> *"Attempt to prove that the proposal ignores language-specific linguistic differences or creates harmful information loss."*

**Objections:**
1. **Indic Script & Morphological Diversity Breaks Token Alignment:** Agglutinative Dravidian languages (`en-ta`, `en-ml`, `en-te`) and Devanagari/Bengali/Gujarati scripts (`en-hi`, `en-mr`, `en-gu`, `ne-en`, `si-en`) have 1-to-many or many-to-1 subword fertility ratios with English. Soft max-alignment $c^{\text{src}}_i = \max_j \tilde{A}_{ij}$ will systematically penalize morphologically rich languages!
2. **Zhao et al. (2019) Warning Applies Here Too:** `en-X` has `DA mean = 70.09` while `X-en` (`ne-en = 36.40`) is genuinely lower quality. Stripping LP-specific calibration signals can worsen raw `MAE` on `en-X` unless group priors are handled carefully.
3. **Zero-Shot `X-en` Has Mixed Scripts (`et-en` Latin vs `ne-en` Devanagari vs `si-en` Sinhala):** `et-en` is Uralic (Latin script), while `ne-en` and `si-en` are Indic/Indo-Aryan (Devanagari/Sinhala). Treating `X-en` as a single homogeneous group hides script-specific failures.

**Mandatory Response / Required Proof:**
- Report all metrics **per language pair** (`en-gu/hi/ml/mr/ta/te`, `et-en`, `ne-en`, `si-en`), never only pooled `X-en`.
- Use **fertility-normalized / entropy-calibrated alignment** rather than raw unnormalized `1 - max`, and test whether $S(x)$ unfairly abstains more on agglutinative Dravidian pairs (`ta/ml/te`) than Indo-Aryan pairs (`hi/mr/gu`) at matched DA!
