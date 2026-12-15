# Novelty Collision Audit — BICAS-QE (Phase D)

Direct comparison against all specified literature:

| Prior Work | Exact Mechanism | Overlap with `BICAS-QE` | Exact Difference in `BICAS-QE` |
|---|---|---|---|
| **Zerva & Martins (TACL 2024)**, *Conformalizing MT Evaluation* | Post-hoc split & Mondrian conformal intervals over COMET/COMETKiwi MCD/heteroscedastic uncertainty | Both aim for reliable, calibrated MT evaluation intervals across quality tiers and languages | Mondrian conformal requires labeled calibration data from every target LP (`X-en` has zero). `BICAS-QE` estimates **test-time alignment sufficiency** $S(x)$ without target-LP labels. |
| **Ethayarajh et al. (ICML 2022)**, *Pointwise $\mathcal{V}$-Information (PVI)* | $\text{PVI}(x \to y) = -\log g'[\emptyset](y) + \log g[x](y)$ | Both formalize whether an input contains sufficient usable evidence for prediction | PVI **requires ground-truth label $Y$** and cannot run at test time. `BICAS-QE` computes a label-free test-time sufficiency proxy from bidirectional token alignment. |
| **Behnke, Fomicheva, & Specia (ACL 2022)**, *Bias Mitigation in MTQE* | Auxiliary binary semantic-divergence task with augmented foils to reduce partial-input target-fluency bias | Both use counterfactual source perturbations during training to enforce source grounding | Behnke et al. only improve point-estimate debiasing; they do **not** output conditional reliability, sufficiency-gated uncertainty, or selective abstention. |
| **Liu et al. (NeurIPS 2020)**, *SNGP* | Spectral normalization + RFF-GP output layer for single-pass distance-aware OOD uncertainty | Both provide single-pass epistemic uncertainty without ensembles | SNGP measures **input-space distance** in pooled $z$ (conflating unseen script `X-en` with alignment failure). `BICAS-QE` measures **relational source-target alignment sufficiency**. |
| **Lee et al. (NeurIPS 2018)**, *Mahalanobis OOD* | Class-conditional Gaussian Mahalanobis distance in hidden space | Both detect OOD shift | Same limitation as SNGP: detects LP/script OOD uniformly rather than per-sentence source-target correspondence. |
| **COMETKiwi / xCOMET / BERTScore** | Cross-encoder scalar-mix / span MQM / max-cosine matching | Bidirectional token interaction & coverage | None of them couple directional coverage & entropy into a **sufficiency-gated reliability/abstention mechanism**. |

---

## Answers to the 6 Mandatory Phase-D Questions

1. **What is already established?** Bidirectional cross-attention, max-cosine token coverage (BERTScore), heteroscedastic uncertainty in QE (Zerva 2022), conformal MT evaluation (Zerva & Martins 2024), distance-aware OOD (SNGP / Mahalanobis), and foil-augmented debiasing (Behnke 2022).
2. **What is the closest architecture?** **COMETKiwi + Zerva et al. (2022) heteroscedastic head**, or **Behnke et al. (2022) + SNGP**.
3. **What is the exact difference?** Explicitly routing bidirectional token alignment residuals ($u_{\text{omit}}, u_{\text{add}}, H_{\text{align}}$) into a test-time **Evidence Sufficiency Gate** $S(x)$ that modulates conditional uncertainty and abstention, rather than pooling into `[CLS]`/scalar-mix or relying solely on input-space distance.
4. **Does `BICAS-QE` introduce a new computational capability?** *Conditionally yes*—**only if** frozen/trained experiments show that bidirectional alignment sufficiency captures **natural within-LP error risk** beyond `SNGP` and `Mahalanobis LP-OOD`!
5. **Is the contribution a new architecture or an application of existing methods?** Honestly, at the component level it **combines existing mechanisms** (cross-attention coverage + distance-aware OOD + selective prediction) for a new QE reliability setting (**Tier 3–4**), unless empirical evidence proves a genuinely distinct capability on natural `X-en`.
6. **What would invalidate the novelty claim?** If frozen bidirectional alignment probes fail to predict natural within-LP error on `Full2443`, or fail to beat `Mahalanobis LP-OOD` / `RBF-GP` on `Unseen Excess-AURC`! *(We are testing this empirically right now in `task-2854`!)*
