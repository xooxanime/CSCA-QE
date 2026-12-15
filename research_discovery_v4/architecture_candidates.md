# Architecture-Level Candidates (15 Distinct Designs Across RQs A, B, and C)

Every candidate below is designed for a compact `MiniLM-L12` (`118M`) or `XLM-R-Base` (`278M`) backbone without external COMETKiwi/XCOMET weights.

---

## Group I: Research Question A — Quality vs. Language Identity

### C1. Dual-Scale Factorized QE (Relative Adequacy + Bounded Group Prior)
1. **Title:** Dual-Scale Factorized QE (`DSF-QE`)
2. **Central Hypothesis:** Decomposing DA into a language-pair-invariant relative quality score $r(x)$ and an uncertainty-gated LP baseline $\mu_g(x)$ avoids Zhao et al.'s (2019) invariance bound while preventing silent `X-en` calibration collapse.
3. **Missing Capability:** Separating within-LP quality ordering from between-LP score priors with explicit out-of-support detection.
4. **Closest Existing Architecture:** Multi-task GroupDRO (Sagawa 2020) / MAD-X (Pfeiffer 2020).
5. **Exact Technical Distinction:** Instead of forcing $Z$ to be LP-invariant or using fixed target-LP adapters, predicts $\hat{y} = \hat{r}(z_q) + (1 - \alpha_{\text{ood}}(z_g)) \hat{\mu}(z_g)$ where $z_q$ is trained strictly via within-LP ranking/z-score and $z_g$ models group baseline with OOD gating.
6. **Math:** $\mathcal{L} = \mathcal{L}_{\text{within-LP}}(\hat{r}, y_{\text{z}}) + \mathcal{L}_{\text{MSE}}(\hat{y}, y) + \lambda \|\text{Cov}(z_q, g)\|_F^2$.
7. **Information Flow:** `Encoder -> [z_q (within-LP head), z_g (LP-prior + Mahalanobis OOD gate)] -> Combined calibrated score + reliability`.
8. **Components:** Shared encoder, $z_q$ projection + pairwise margin head, $z_g$ LP classifier + Mahalanobis detector, gated sum.
9. **Training Objective:** Joint within-LP z-score/ranking loss + global DA MSE + HSIC/covariance penalty on $z_q$.
10. **Inference:** Computes $\hat{r}$, checks $z_g$ distance to training LP centroids; if OOD (`X-en`), down-weights $\hat{\mu}(z_g)$ and flags low baseline confidence.
11. **Data:** `train.parquet` (`en-X` DA + LP labels).
12. **Compute:** ~10 min/epoch on 1 GPU / ~45 min CPU; 118M + <1M head params.
13. **Limitations:** Still needs within-LP ranking variance; `z_g` gate is input-space OOD rather than adequacy-aware.
14. **Falsification:** Fails if `Unseen MAE` and `Within-LP Macro r` do not both beat `v22_exp1` and `INLP`.
15. **Contribution:** Clean resolution to Zhao et al. (2019) vs LP-bias dilemma in QE.

### C2. Counterfactual Language-Pair Permutation Invariance Network
1. **Title:** Language-Conditional Hypernetwork Calibration (`LCH-QE`)
2. **Central Hypothesis:** A hypernetwork conditioned on a continuous language-typology embedding generates LP-specific affine calibration weights, generalizing to unseen LPs via typological proximity.
3. **Missing Capability:** Zero-shot calibration transfer to unseen `X-en` directions via continuous language representations.
4. **Closest Existing Architecture:** Hypernetworks / MAD-X language adapters (Pfeiffer 2020).
5. **Exact Technical Distinction:** Generates only the 2-parameter calibration head $(\gamma_g, \beta_g)$ from frozen typological/script embeddings rather than full adapter blocks.
6. **Math:** $(\gamma, \beta) = H(e_{\text{src}}, e_{\text{tgt}}); \quad \hat{y} = \gamma \cdot f(z) + \beta$.
7. **Information Flow:** `[src, mt] -> Encoder -> f(z)` in parallel with `(lang_id_feats) -> Hypernet -> (gamma, beta) -> y_hat`.
8. **Components:** Backbone, quality scorer, 2-layer hypernetwork.
9. **Training Objective:** MSE + L2 regularization on hypernetwork weights.
10. **Inference:** Single forward pass using source/target language script/typology features.
11. **Data:** DA + language metadata.
12. **Compute:** Minimal (<0.5M extra params).
13. **Limitations:** Only 6 training LPs (`en-X`, all with `src=en`) makes learning a target-direction hypernetwork severely underdetermined!
14. **Falsification:** Hypernetwork overfits `src=en` and fails on `X-en`.
15. **Contribution:** Negative/limited unless trained on diverse WMT directions.

### C3. Adversarial-Free Mutual Information Minimization with Quality Conditioning
1. **Title:** Conditional Mutual Information Bottleneck (`CMIB-QE`)
2. **Central Hypothesis:** Minimizing $I(Z; G \mid Y)$ (conditional on DA) removes spurious LP leakage without violating Zhao et al. (2019) when $P(Y \mid G)$ shifts.
3. **Missing Capability:** Disentangling LP nuisance *conditionally* given quality rather than marginally.
4. **Closest Existing Architecture:** Conditional DANN / vFAE (Louizos 2016).
5. **Exact Technical Distinction:** Conditions the LP adversary / CLUB MI upper bound on discretized DA bins $Y_{\text{bin}}$, preserving LP variance explained by true DA.
6. **Math:** $\min \mathcal{L}_{\text{DA}} + \beta \hat{I}_{\text{CLUB}}(Z; G \mid Y_{\text{bin}})$.
7. **Information Flow:** `Encoder -> z -> DA head` and `[z, embed(Y_bin)] -> CLUB MI estimator`.
8. **Components:** Backbone, DA head, conditional variational MI estimator.
9. **Training Objective:** DA regression + conditional MI upper bound minimization.
10. **Inference:** Standard forward pass through `z -> DA head`.
11. **Data:** `train.parquet` (DA + LP).
12. **Compute:** Moderate (+15% training overhead).
13. **Limitations:** No native reliability/abstention mechanism for unseen `X-en`.
14. **Falsification:** Fails to outperform standard ERM on `Within-LP Macro r` and `X-en MAE`.
15. **Contribution:** Fixes marginal invariance flaw in multilingual QE.

### C4. Within-Pair Contrastive Ranking + Global Anchor Calibration
1. **Title:** Rank-First Anchor-Calibrated QE (`RFAC-QE`)
2. **Central Hypothesis:** Decoupling training into pure within-LP Spearman/rank learning (immune to between-LP DA shifts) followed by a lightweight uncertainty-aware anchor calibrator eliminates Simpson's Paradox.
3. **Missing Capability:** Training representations strictly on within-LP quality gradients.
4. **Closest Existing Architecture:** Pairwise ranking QE (`E4` / `V21-C`).
5. **Exact Technical Distinction:** Removes raw MSE from the encoder entirely during Phase 1 so encoder gradients cannot exploit LP-mean shortcuts.
6. **Math:** $\mathcal{L}_{\text{enc}} = \sum_{g} \text{ListNet/MarginRank}_g(f(z_i), y_i)$.
7. **Information Flow:** `Encoder -> rank-only z -> score -> post-hoc/anchor calibrator`.
8. **Components:** Backbone + ranking head + monotonic calibrator.
9. **Training Objective:** Stratified within-LP differentiable ranking loss.
10. **Inference:** Outputs rank score + calibrated DA.
11. **Data:** `train.parquet`.
12. **Compute:** Low.
13. **Limitations:** Post-hoc calibrator still cannot know the true offset of unseen `X-en` (`36.40` vs `70.09`).
14. **Falsification:** Within-LP Macro $r$ does not improve over `v22_exp1`.
15. **Contribution:** Clean training recipe, but low architectural novelty.

### C5. Script-Agnostic Lexical-Semantic Dual-Stream Encoder
1. **Title:** Dual-Stream Script-Separated QE (`DSS-QE`)
2. **Central Hypothesis:** Separating cross-lingual semantic alignment (deep layers) from surface script/LP statistics (shallow layers) reduces LP-identity dominance in the quality head.
3. **Missing Capability:** Explicit architectural isolation of surface script vs deep semantic features.
4. **Closest Existing Architecture:** Artetxe et al. (ACL 2020) / scalar-mix COMET.
5. **Exact Technical Distinction:** Uses learned layer-gating that suppresses shallow LP-identifying layers for the adequacy head while routing them to an OOD detector.
6. **Math:** $z_{\text{adeq}} = \sum_{l=L/2}^{L} w_l h^{(l)}, \quad z_{\text{lp}} = \sum_{l=1}^{L/2} u_l h^{(l)}$.
7. **Information Flow:** `Transformer layers 1..6 -> z_lp (OOD/LP)` and `layers 7..12 -> z_adeq (DA)`.
8. **Components:** Layerwise attention split + dual heads.
9. **Training Objective:** DA loss on $z_{\text{adeq}}$ + LP-probe on $z_{\text{lp}}$.
10. **Inference:** Single pass.
11. **Data:** `train.parquet`.
12. **Compute:** Minimal.
13. **Limitations:** Deep layers of MiniLM/XLM-R still retain LP identity.
14. **Falsification:** LP probe accuracy on $z_{\text{adeq}}$ remains $>40\%$.
15. **Contribution:** Incremental layer-routing variant.

---

## Group II: Research Question B — Conditional Prediction Reliability

### C6. Evidence-Coupled Spectral-Normalized Gaussian Process QE (`EC-SNGP-QE`)
1. **Title:** Evidence-Coupled Distance-Aware QE (`EC-SNGP-QE`)
2. **Central Hypothesis:** Replacing unconstrained MLP variance heads with a Spectral-Normalized Random Fourier Feature GP (SNGP) conditioned on cross-lingual alignment features prevents confident-when-wrong collapse on unseen `X-en`.
3. **Missing Capability:** Single-pass distance-aware epistemic uncertainty in QE.
4. **Closest Existing Architecture:** SNGP (Liu et al., NeurIPS 2020) + Zerva et al. (EMNLP 2022).
5. **Exact Technical Distinction:** Applies spectral normalization to QE pooling/head projections and combines RFF-GP epistemic variance with an aleatoric variance head for risk-controlled selective QE.
6. **Math:** $k(z, z') = \exp(-\|z-z'\|^2 / 2\ell^2), \quad \sigma_{\text{epi}}^2(x) = \phi(z)^T (I + \Phi^T \Phi)^{-1} \phi(z)$.
7. **Information Flow:** `Encoder -> SN-Projection -> [RFF-GP Mean + Epistemic Var, Aleatoric Var] -> Selective Risk`.
8. **Components:** Backbone, spectrally-normalized linear layers, RFF-GP covariance layer.
9. **Training Objective:** Heteroscedastic Gaussian NLL + GP Laplace approximation.
10. **Inference:** Single forward pass outputs $(\hat{y}, \sigma_{\text{epi}}^2, \sigma_{\text{ale}}^2)$.
11. **Data:** `train.parquet`.
12. **Compute:** Very low (+2% overhead).
13. **Limitations:** Distance in pooled $z$ space may flag *all* unseen-script inputs (`X-en`) as OOD even when some `et-en` translations are easy, conflating language-OOD with translation-adequacy failure.
14. **Falsification:** Fails to beat `E5_Uncertainty` on `Unseen Excess_AURC` and `Unc_Err_Spearman`.
15. **Contribution:** First SNGP adaptation to multilingual QE, though mostly an application of Liu et al. (2020).

### C7. Covariate-Continuous Group-Conditional Conformal QE (`CG-ConfQE`)
1. **Title:** Label-Free Covariate-Conditional Conformal QE (`CG-ConfQE`)
2. **Central Hypothesis:** Using continuous reliability covariates (alignment coverage, latent distance, LP entropy) inside Gibbs et al.'s (2025) localized conformal quantile regression achieves valid subgroup coverage on unseen `X-en` without `X-en` calibration labels.
3. **Missing Capability:** Subgroup-valid uncertainty intervals for zero-shot language pairs.
4. **Closest Existing Architecture:** Zerva & Martins (TACL 2024) + Gibbs et al. (2025).
5. **Exact Technical Distinction:** Replaces discrete Mondrian LP lookup (impossible for unseen `X-en`) with continuous basis functions over alignment-sufficiency and manifold-distance features.
6. **Math:** $\min_{f \in \mathcal{F}} \mathbb{E}[\rho_{1-\alpha}(|y - \hat{y}| - f(\psi(x)))] + \lambda \|f\|^2$.
7. **Information Flow:** `Frozen QE -> reliability covariates psi(x) -> Conformal quantile f(psi(x)) -> interval`.
8. **Components:** Frozen/trained QE + pinball-loss quantile calibrator over $\psi(x)$.
9. **Training Objective:** Pinball loss on validation residuals $|y - \hat{y}|$.
10. **Inference:** Zero-overhead post-hoc interval & abstention score.
11. **Data:** `val.parquet` (`en-X` only).
12. **Compute:** Seconds on CPU.
13. **Limitations:** Post-hoc wrapper—cannot fix the underlying point predictor's representation if $\psi(x)$ lacks adequacy features.
14. **Falsification:** 90% empirical coverage on `X-en` remains $<75\%$.
15. **Contribution:** Strong post-hoc calibration method, limited architectural novelty alone.

### C8. Selective-Risk Conditional Mixture-of-Experts QE (`SR-MoE-QE`)
1. **Title:** Reliability-Gated Selective Mixture-of-Experts (`SR-MoE-QE`)
2. **Central Hypothesis:** Routing inputs to specialized quality experts *plus an explicit abstention/fallback expert* trained with a SelectiveNet coverage constraint isolates high-risk inputs.
3. **Missing Capability:** Joint optimization of quality prediction and conditional abstention inside routing.
4. **Closest Existing Architecture:** SelectiveNet (Geifman & El-Yaniv 2019) + Switch/MoE (Shazeer 2017).
5. **Exact Technical Distinction:** Adds a dedicated null/abstention expert whose routing weight $g_{\text{abs}}(x)$ directly controls selective risk at target coverage $c$.
6. **Math:** $\mathcal{L} = \frac{1}{c}\sum_i (1 - g_{\text{abs}}(x_i)) \mathcal{L}_{\text{DA}}(x_i) + \lambda \max(0, c - \bar{g}_{\text{keep}})^2$.
7. **Information Flow:** `Encoder -> Router -> [E_1..E_K, E_abstain] -> weighted pred + abstention score`.
8. **Components:** Backbone, $K$ MLP experts, router, abstention loss.
9. **Training Objective:** Selective risk-coverage loss.
10. **Inference:** Abstains when $g_{\text{abs}}(x) > \tau$.
11. **Data:** `train.parquet`.
12. **Compute:** Moderate.
13. **Limitations:** Router can still collapse to routing all unseen `X-en` indiscriminately or overfit `en-X` cues.
14. **Falsification:** `AURC` fails to beat `E5_Uncertainty`.
15. **Contribution:** Application of SelectiveNet to MoE QE.

### C9. Asymmetric Epistemic-Aleatoric Evidential Prior with Manifold Anchoring
1. **Title:** Manifold-Anchored Evidential QE (`MAE-QE`)
2. **Central Hypothesis:** Anchoring the Normal-Inverse-Gamma evidence parameter $\nu$ to a radial basis kernel density over training representations prevents evidential collapse on OOD `X-en`.
3. **Missing Capability:** Fixing Amini et al. (2020) evidential overconfidence under shift.
4. **Closest Existing Architecture:** Deep Evidential Regression (Amini et al., NeurIPS 2020).
5. **Exact Technical Distinction:** Replaces unconstrained $\nu(x) = \text{Softplus}(w^T z)$ with $\nu(x) = \nu_{\max} \cdot k_{\text{RBF}}(z, \mathcal{M}_{\text{train}})$, guaranteeing $\nu \to 0$ (high epistemic variance) far from training support.
6. **Math:** $\text{Var}_{\text{epi}} = \frac{\beta}{\nu(x)(\alpha - 1)}, \quad \nu(x) = \nu_0 \max_m \exp(-\|z - c_m\|^2 / 2\sigma^2)$.
7. **Information Flow:** `Encoder -> z -> [gamma, alpha, beta] + K-means prototype RBF -> nu(x) -> NIG uncertainty`.
8. **Components:** Backbone, NIG head, $M$ learned latent prototypes.
9. **Training Objective:** NIG NLL + evidence regularizer.
10. **Inference:** Single pass.
11. **Data:** `train.parquet`.
12. **Compute:** Low.
13. **Limitations:** Shares SNGP's weakness: prototype distance measures *input* OOD, not *source-target evidence sufficiency*.
14. **Falsification:** `Unc_Err_Spearman` on `X-en` remains $< 0.15$.
15. **Contribution:** Fixes evidential regression collapse, moderate novelty.

### C10. Residual-Error Meta-Predictor with Cross-Signal Features
1. **Title:** Second-Order Error Meta-Predictor (`EMP-QE`)
2. **Central Hypothesis:** A lightweight second-order head trained on frozen encoder states + prediction variance + token-entropy features directly predicts expected $|\hat{y} - y|$ for selective abstention.
3. **Missing Capability:** Decoupling error-risk prediction from DA regression gradients.
4. **Closest Existing Architecture:** Kamath et al. (ACL 2020) selective QA calibrator.
5. **Exact Technical Distinction:** Uses cross-signal discrepancy features (sentence score vs token-alignment variance) as input to a detached error predictor.
6. **Math:** $\hat{e}(x) = g_\psi(\text{sg}[z], \text{sg}[\hat{y}], \text{disp}(x))$.
7. **Information Flow:** `Frozen QE -> features -> Error Meta-Head -> selective score`.
8. **Components:** Frozen QE + 2-layer MLP error predictor.
9. **Training Objective:** Huber loss on $|y - \hat{y}|$ on held-out `val` split.
10. **Inference:** Single pass.
11. **Data:** `val.parquet`.
12. **Compute:** Very low.
13. **Limitations:** Fails if `val` only contains `en-X` and lacks `X-en` error patterns.
14. **Falsification:** `Excess_AURC` on `X-en` does not improve over `E5`.
15. **Contribution:** Standard post-hoc error predictor (low novelty).

---

## Group III: Research Question C — Evidence Sufficiency

### C11. Bidirectional Cross-Attention Coverage & Sufficiency Bottleneck (`BICAS-QE`)
1. **Title:** Bidirectional Cross-Attention Sufficiency-Gated QE (`BICAS-QE`)
2. **Central Hypothesis:** Explicitly decomposing cross-encoder representations into (i) **bidirectional source$\leftrightarrow$MT alignment coverage** ($c_{\text{src}\to\text{mt}}, c_{\text{mt}\to\text{src}}$), (ii) **unaligned residual mass** (omissions/hallucinations), and (iii) **adequacy vs. sufficiency gating** allows the model to distinguish *low translation quality* from *insufficient cross-lingual grounding* at test time.
3. **Missing Capability:** Test-time quantification of **source-target evidence sufficiency** (missing in all existing QE architectures, proved by `Exp C`).
4. **Closest Existing Architecture:** COMETKiwi (Rei 2022) / BERTScore (Zhang 2020) / PVI (Ethayarajh 2022).
5. **Exact Technical Distinction:** Unlike COMETKiwi (which pools `[CLS]`/scalar-mix into an unconstrained vector) or BERTScore (symmetric max-cosine without reliability), `BICAS-QE` computes a **differentiable optimal-transport / soft-bidirectional alignment matrix** $A \in [0,1]^{L_s \times L_t}$ between source and MT token states, extracts **asymmetric coverage & contradiction vectors** $(v_{\text{cov}}, v_{\text{omit}}, v_{\text{halluc}})$, and computes an **Evidence Sufficiency Score** $S(x) \in [0,1]$ from alignment entropy and cross-lingual support density, which gates both the DA prediction confidence and selective abstention!
6. **Math:**
   $$A_{ij} = \text{softmax}_j(\frac{q_i^T k_j}{\sqrt{d}}), \quad \tilde{A}_{ij} = \text{softmax}_i(\frac{q_i^T k_j}{\sqrt{d}})$$
   $$u_i^{\text{omit}} = 1 - \max_j \tilde{A}_{ij}, \quad u_j^{\text{add}} = 1 - \max_i A_{ij}, \quad S(x) = \sigma(w^T [\bar{c}_{\text{bi}}; H(A); \|\nabla_{\text{src}} z\|])$$
7. **Information Flow:** `Encoder -> Split (H_src, H_mt) -> Bidirectional Cross-Alignment Matrix A -> [Aligned Evidence z_align, Unaligned Residual z_unalign, Sufficiency Score S(x)] -> [DA Score, Sufficiency-Calibrated Reliability]`.
8. **Components:** Shared encoder, source/MT token splitter, bidirectional cross-attention alignment module, sufficiency estimator $S(x)$, adequacy regressor, reliability/abstention gate.
9. **Training Objective:** DA regression + **self-supervised counterfactual sufficiency loss** (source-omission / source-shuffle / partial-deletion pairs constructed *automatically* from `train.parquet` with zero extra human labels, enforcing $S(x_{\text{corrupt}}) < S(x_{\text{orig}})$!).
10. **Inference:** Single pass (or optional counterfactual check) outputs $(\hat{y}, S(x), \hat{\sigma}_{\text{cond}})$; abstains when $S(x) < \tau$.
11. **Data:** `train.parquet` (`en-X` only; self-supervised counterfactuals require zero extra labels!).
12. **Compute:** +8% FLOPs over MiniLM-L12 (pure $L_s \times L_t$ attention on length $\le 128$).
13. **Limitations:** Requires careful regularization so $S(x)$ does not conflate genuine MT omissions (valid low-DA translations) with encoder alignment failure (unseen scripts / missing source).
14. **Falsification:** If `S(x)` fails to drop monotonically under `Exp C` perturbations (`50%`, `100%` omission, shuffle) OR if `BICAS-QE` fails to outperform `E5`/`v22_exp2` on `X-en` `AURC` and `Unc_Err_Spearman`.
15. **Contribution:** First QE architecture with a self-supervised **test-time evidence sufficiency bottleneck** linking bidirectional token alignment directly to conditional reliability and abstention.

### C12. Test-Time Predictive $\mathcal{V}$-Information Estimator (`PVI-Net-QE`)
1. **Title:** Amortization of Pointwise $\mathcal{V}$-Information for QE (`APVI-QE`)
2. **Central Hypothesis:** Training a lightweight auxiliary predictor to estimate the *expected* information gain $\widehat{\text{PVI}}(x) = \log p(\hat{y} \mid \text{src}, \text{mt}) - \log p(\hat{y} \mid \emptyset, \text{mt})$ at test time (without true $Y$) measures whether the source actually contributed usable evidence to the judgment.
3. **Missing Capability:** Amortized test-time $\mathcal{V}$-information (Ethayarajh et al. 2022 requires $Y$).
4. **Closest Existing Architecture:** PVI (Ethayarajh et al., ICML 2022) + Behnke et al. (ACL 2022).
5. **Exact Technical Distinction:** Computes the divergence between the full-input predictive distribution $p_\theta(y \mid s, t)$ and target-only distribution $p_\theta(y \mid \emptyset, t)$ as a **JSD/KL evidence-gain score** $D_{\text{KL}}(p(y|s,t) \,\|\, p(y|\emptyset,t))$ at test time!
6. **Math:** $E_{\text{gain}}(x) = D_{\text{KL}}(\mathcal{N}(\mu_{s,t}, \sigma_{s,t}^2) \,\|\, \mathcal{N}(\mu_{\emptyset,t}, \sigma_{\emptyset,t}^2))$.
7. **Information Flow:** Two passes `(src, mt)` and `("", mt)` -> Gaussian predictive distributions -> KL divergence = source evidence gain.
8. **Components:** Probabilistic QE head + KL evidence-gain module.
9. **Training Objective:** Heteroscedastic NLL on `(src, mt)` and `("", mt)` + margin loss on `E_gain` for shuffled vs matched sources.
10. **Inference:** 2 forward passes (`2x` latency).
11. **Data:** `train.parquet`.
12. **Compute:** 2× inference cost.
13. **Limitations:** As seen in `CF-QE` validation, `("", mt)` is OOD for a cross-encoder; also, if `mt` is fluent gibberish and `("", mt)` predicts 80 while `(src, mt)` predicts 80, `E_gain` is 0 (good!), *but* if `(src, mt)` ignores the source too, `E_gain` is also 0—cannot separate "source unnecessary" from "model ignored source".
14. **Falsification:** `E_gain` fails to correlate with `|Error|` on `X-en` or `Exp C` partial-deletion.
15. **Contribution:** Interesting test-time PVI proxy, but 2× cost and OOD empty-source flaw.

### C13. Dual-Graph Semantic Coverage & Factuality QE (`DG-QE`)
1. **Title:** Cross-Lingual Semantic Graph Coverage QE (`DG-QE`)
2. **Central Hypothesis:** Constructing soft dependency/phrase graphs over source and MT tokens and performing graph-matching message passing detects structural omissions and role reversals better than flat pooling.
3. **Missing Capability:** Relational/structural adequacy matching.
4. **Closest Existing Architecture:** Graph-based MT evaluation / GNNs.
5. **Exact Technical Distinction:** Graph attention between source/MT sub-trees + unmatched-node pooling for abstention.
6. **Math:** $h_i^{(k+1)} = \text{GNN}(h_i^{(k)}, A_{\text{intra}}, A_{\text{cross}})$.
7. **Information Flow:** `Encoder -> token nodes -> intra+cross GNN -> matched/unmatched readout`.
8. **Components:** Encoder + syntactic/attention graph builder + GNN.
9. **Training Objective:** DA MSE + node-coverage regularizer.
10. **Inference:** Single pass.
11. **Data:** Needs reliable Indic parsers (unavailable/noisy for `gu/ml/mr/ne/si`!).
12. **Compute:** High preprocessing & GNN overhead.
13. **Limitations:** Dependency parsers for low-resource Indic languages (`ne-en`, `si-en`, `en-gu/ml`) are brittle and noisy.
14. **Falsification:** Parser noise degrades `Seen_r` vs `v22_exp1`.
15. **Contribution:** Impractical for low-resource Indic QE without external parsers.

### C14. Evidential Information Bottleneck with Source-Sufficiency Routing (`EIB-SR`)
1. **Title:** Evidential Information Bottleneck with Sufficiency Routing (`EIB-SR`)
2. **Central Hypothesis:** Combining a Variational Information Bottleneck (VIB) over cross-lingual representations with an evidential uncertainty head and a dynamic sufficiency router forces the model to compress LP nuisance while preserving adequacy evidence—and route low-sufficiency inputs to abstention.
3. **Missing Capability:** Unified compression of LP nuisance + sufficiency-driven evidential abstention.
4. **Closest Existing Architecture:** Deep VIB (Alemi 2017) + Deep Evidential Regression (Amini 2020).
5. **Exact Technical Distinction:** Replaces global isotropic VIB prior $\mathcal{N}(0, I)$ with an **alignment-conditioned prior** $\mathcal{N}(0, \sigma_{\text{align}}^2(x) I)$ where low cross-lingual alignment increases prior variance and triggers high epistemic uncertainty + abstention.
6. **Math:** $\mathcal{L} = \mathbb{E}_q[-\log p(y|z)] + \beta \, D_{\text{KL}}(q(z|x) \,\|\, \mathcal{N}(0, \sigma_{\text{align}}^2(x) I))$.
7. **Information Flow:** `Encoder -> [q(z|x), alignment prior] -> VIB sample z -> Evidential NIG head -> (y_hat, epi_unc, abstain)`.
8. **Components:** Backbone, stochastic VIB encoder, alignment-prior network, NIG head.
9. **Training Objective:** NIG NLL + alignment-conditioned KL.
10. **Inference:** Deterministic mean pass (or $K$-sample MC) + abstention.
11. **Data:** `train.parquet`.
12. **Compute:** Low (+5%).
13. **Limitations:** Combining VIB + NIG can be tricky to stabilize during optimization.
14. **Falsification:** Fails to beat `E5` on `X-en` `AURC` or `Seen_r`.
15. **Contribution:** Principled information-theoretic bridge between sufficiency and evidential uncertainty.

### C15. Contrastive Foil-Calibrated Adequacy & Abstention Network (`CFAN-QE`)
1. **Title:** Contrastive Foil-Calibrated Adequacy & Abstention (`CFAN-QE`)
2. **Central Hypothesis:** Training the reliability head explicitly on a **synthetic counterfactual adequacy-sufficiency spectrum** (intact $\to$ partial omission $\to$ entity swap $\to$ shuffled source) alongside DA teaches the model a calibrated boundary between *adequacy errors* and *insufficient evidence*.
3. **Missing Capability:** Explicit supervision of the reliability boundary under controlled evidence degradation.
4. **Closest Existing Architecture:** Behnke et al. (ACL 2022) + Xin et al. (ACL 2021) abstention.
5. **Exact Technical Distinction:** Instead of just training an auxiliary binary foil classifier (Behnke 2022), uses a **monotone sufficiency-risk ranking loss** over synthetic degradations so predicted reliability decreases smoothly with evidence loss, coupled with conformal risk control.
6. **Math:** $\mathcal{L} = \mathcal{L}_{\text{DA}} + \lambda_1 \mathcal{L}_{\text{NLL}} + \lambda_2 \sum_{k < k'} \max(0, m - (r(x^{(k)}) - r(x^{(k')})))$.
7. **Information Flow:** `Encoder -> [DA head, Reliability r(x) trained on degradation hierarchy] -> Conformalized Selective Output`.
8. **Components:** Backbone, DA head, reliability head, counterfactual degradation generator.
9. **Training Objective:** DA + heteroscedastic NLL + monotone reliability ranking.
10. **Inference:** Single pass; zero extra latency.
11. **Data:** `train.parquet` (self-generated degradations).
12. **Compute:** Moderate (+30% training batch size for degraded views; 1× inference).
13. **Limitations:** Synthetic degradations (deletion/shuffle) may not fully mimic natural `X-en` script shift unless paired with distance awareness!
14. **Falsification:** Reliability fails to generalize from synthetic `en-X` degradations to natural `X-en` errors (`AURC` on `X-en`).
15. **Contribution:** Practical training paradigm for `BICAS-QE` / `EC-SNGP-QE`, but lighter on structural novelty alone.
