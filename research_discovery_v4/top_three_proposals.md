# Top Three Research Proposals (Section 13)

---

## Proposal 1: `BICAS-QE` — Bidirectional Cross-Attention Sufficiency-Gated Quality Estimation

1. **Research Title:** *BICAS-QE: Test-Time Evidence Sufficiency and Conditional Reliability for Multilingual Machine Translation Quality Estimation*
2. **Abstract:** Multilingual QE models trained on limited low-resource data exhibit silent, confident-when-wrong failures on unseen translation directions (`X-en MAE = 34.38`, `Unc_Err_Spearman = -0.0933`) and fail to detect missing or contradictory source evidence (`Exp C`: omitting 100% of the source lowers predicted uncertainty). We propose `BICAS-QE`, a compact (`118M` MiniLM-L12) architecture that decomposes cross-encoder token states into a differentiable bidirectional source$\leftrightarrow$MT alignment matrix, extracts unaligned omission/addition residuals and alignment entropy, and computes a test-time **Evidence Sufficiency Score** $S(x) \in [0,1]$ trained via self-supervised counterfactual degradations. $S(x)$ directly modulates conditional uncertainty $\hat{\sigma}_{\text{cond}}(x)$ and selective abstention, enabling reliable risk-coverage control across seen and zero-shot language pairs.
3. **Motivation:** `Exp B` and `Exp C` prove that existing heteroscedastic uncertainty heads (`v22_exp2`) collapse under unseen-direction shift and cannot detect missing source evidence.
4. **Literature Gap:** Bridges **Zerva & Martins (TACL 2024)** (Mondrian conformal fails without target-LP calibration labels), **Ethayarajh et al. (ICML 2022)** (PVI requires ground-truth $Y$), and **Behnke et al. (ACL 2022)** (partial-input bias mitigation without conditional abstention).
5. **Formal Task Definition:** Given $(s, t) \in \mathcal{X}_{\text{src}} \times \mathcal{X}_{\text{mt}}$, output $(\hat{y}, S(x), \hat{\sigma}_{\text{cond}}(x))$ minimizing DA error on accepted predictions $\{x : S(x) \ge \tau\}$ while bounding conditional risk $\mathbb{E}[|y - \hat{y}| \mid g, S(x) \ge \tau]$ across both seen (`en-X`) and unseen (`X-en`) groups $g$.
6. **Architecture:** `MiniLM-L12` encoder $\to$ Span splitter $(H_s, H_t)$ $\to$ Bidirectional Soft-Alignment Matrix $A, \tilde{A}$ $\to$ Residual & Entropy Readout $(z_{\text{align}}, u_{\text{omit}}, u_{\text{add}}, H(A))$ $\to$ Sufficiency Gate $S(x)$ + Adequacy Regressor $\hat{y}$ + Sufficiency-Scaled Uncertainty $\hat{\sigma}_{\text{cond}}$.
7. **Mathematical Formulation:** See `top_five_architectures.md` §1.
8. **Training Strategy:** 3 epochs on `train.parquet` (`2,167` valid `en-X` pairs) with joint loss $\mathcal{L} = \mathcal{L}_{\text{NIG/NLL}}(y, \hat{y}, \hat{\sigma}) + \lambda_1 \mathcal{L}_{\text{within-LP-rank}} + \lambda_2 \mathcal{L}_{\text{suff}}(S(x_{\text{orig}}), S(x_{\text{degraded}}))$, where degraded views are generated *in-batch* (50% source drop, 100% omission, shuffled source) with zero extra human labels.
9. **Inference Procedure:** Single forward pass (`batch_size=64`); optionally pair with post-hoc `CG-ConfQE` (`val.parquet`) for calibrated intervals.
10. **Datasets:** `train.parquet` (train), `val.parquet` (val + conformal cal), `Full2443` & `Probe300` (evaluation across 6 `en-X` + 3 unseen `X-en` pairs).
11. **Baselines:** `v22_exp1` (3 seeds), `v22_exp2` (heteroscedastic), `E5_Uncertainty`, `E6 XLM-R-Base`, `MiniLM + SNGP`, `MiniLM + Behnke et al. (2022)` auxiliary foil head, `COMETKiwi` (external).
12. **Ablations:** (a) Remove $S(x)$ gating; (b) Remove counterfactual sufficiency loss; (c) Replace bidirectional alignment with `[CLS]` SNGP; (d) Fertility-normalized vs raw max-alignment; (e) LP-OOD Mahalanobis baseline comparison.
13. **Evaluation Metrics:** Within-LP Macro $r$, `Seen_r`, `Unseen_r`, `AURC`, `Excess_AURC`, within-LP `Unc_Err_Spearman`, 90% per-LP empirical coverage, and `Exp C` monotonicity.
14. **Statistical Methodology:** 3 random seeds (`42, 43, 44`), paired stratified bootstrap (`B=2,000`, 95% CIs), Holm-Bonferroni correction across 9 LPs.
15. **Computational Budget:** ~15–20 min/seed on 1 consumer GPU (or ~1.5 hr CPU) for 3 epochs on 2.4k examples (`118M` params).
16. **Expected Contribution:** First compact QE architecture with test-time bidirectional evidence sufficiency driving conditional reliability and abstention.
17. **Limitations:** Synthetic degradations must not overfit `Exp C` without improving natural `X-en` `Excess_AURC`; agglutinative Dravidian fertility differences require careful normalization.
18. **Falsification Conditions:** Reject if (i) `BICAS-QE` fails to beat `MiniLM + SNGP` or `Mahalanobis LP-OOD` on **natural, unperturbed** `X-en` `Excess_AURC` and within-LP `Unc_Err_Spearman`, or (ii) `Seen_r` degrades $>0.02$ vs `v22_exp1`.

---

## Proposal 2: `EIB-SR` — Evidential Information Bottleneck with Sufficiency Routing

1. **Research Title:** *EIB-SR: Alignment-Conditioned Evidential Information Bottlenecks for Reliable Zero-Shot Quality Estimation*
2. **Abstract:** Standard Deep Evidential Regression (`Amini et al., 2020`) collapses into overconfidence under unseen-direction shift (`X-en`). `EIB-SR` bridges Variational Information Bottlenecks (`Alemi et al., 2017`) with NIG evidential regression by conditioning the VIB prior variance $\sigma_{\text{align}}^2(x)$ on bidirectional source-target alignment strength, ensuring low-evidence inputs automatically revert to high-entropy priors.
3. **Motivation:** Fixes evidential collapse (`v22_exp2`) in a single principled probabilistic objective without ad-hoc scaling.
4. **Literature Gap:** Unifies VIB (Alemi 2017) + Evidential Regression (Amini 2020) + Cross-lingual alignment prior.
5. **Formal Task Definition:** Predict NIG parameters $(\gamma, \nu, \alpha, \beta)$ and epistemic variance $\text{Var}_{\text{epi}} = \frac{\beta}{\nu(\alpha-1)}$ under alignment-conditioned KL regularization.
6. **Architecture:** `MiniLM-L12` $\to$ Stochastic VIB bottleneck $q(z|x)$ + Alignment Prior Net $\sigma_{\text{align}}^2(x)$ $\to$ NIG Evidential Head.
7. **Math:** $\mathcal{L} = \mathcal{L}_{\text{NIG}} + \beta_{\text{IB}} D_{\text{KL}}(q(z|x) \,\|\, \mathcal{N}(0, \sigma_{\text{align}}^2(x) I))$.
8. **Training Strategy:** 3 epochs on `train.parquet` with KL warm-up.
9. **Inference Procedure:** Deterministic mean pass ($\mu_z \to$ NIG head); abstain when $\text{Var}_{\text{epi}} > \tau$.
10. **Datasets / Baselines / Metrics / Stats:** Same controlled suite as Proposal 1.
11. **Ablations:** Fixed prior $\mathcal{N}(0,I)$ vs alignment prior $\sigma_{\text{align}}^2(x)$; with/without NIG evidence regularizer.
12. **Computational Budget:** ~15 min/seed on 1 GPU (`118M` params).
13. **Expected Contribution:** Principled single-pass probabilistic uncertainty that resists OOD collapse.
14. **Limitations:** VIB + NIG joint optimization can be sensitive to $\beta_{\text{IB}}$ schedule.
15. **Falsification Conditions:** Reject if `Unc_Err_Spearman` on `X-en` fails to exceed `+0.20` or lags behind `EC-SNGP-QE`.

---

## Proposal 3: `DSF-QE` — Dual-Scale Factorized Quality Estimation

1. **Research Title:** *DSF-QE: Separating Within-Language Adequacy from Out-of-Support Group Priors in Multilingual QE*
2. **Abstract:** Following Zhao et al. (ICML 2019), forcing LP-invariant representations harms QE when true DA distributions shift across languages (`70.09` vs `47.20`). `DSF-QE` factorizes predictions into a within-LP relative adequacy stream $z_q$ and an OOD-gated LP prior stream $z_g$, preventing silent calibration failure on unseen `X-en`.
3. **Motivation:** Directly resolves `Exp A` (`LP` explains `+8.45%` residual `|Error|` variance beyond DA; `ne-en` MAE `39.55`).
4. **Literature Gap:** Operationalizes Zhao et al. (2019) + Sagawa et al. (2020) for zero-shot test groups.
5. **Formal Task Definition:** Predict $\hat{y}(x) = \hat{r}(z_q) + (1 - \alpha_{\text{ood}}(z_g)) \hat{\mu}(z_g)$ plus OOD reliability flag $\alpha_{\text{ood}}$.
6. **Architecture:** Dual-head `MiniLM-L12` with covariance-penalized $z_q$ and Mahalanobis-gated $z_g$.
7. **Math:** $\mathcal{L} = \mathcal{L}_{\text{within-LP}}(r, y_z) + \mathcal{L}_{\text{MSE}}(\hat{y}, y) + \lambda \|\text{Cov}(z_q, g)\|_F^2$.
8. **Training / Inference / Datasets / Baselines / Metrics:** Same controlled protocol as Proposal 1; compared directly against `INLP`, `GroupDRO`, and `v22_exp1`.
9. **Computational Budget:** ~12 min/seed on 1 GPU.
10. **Expected Contribution:** Resolves the Simpson's Paradox and LP-invariance trade-off in multilingual QE.
11. **Limitations:** Only handles group-level calibration, not instance-level source-target evidence sufficiency (`Exp C`).
12. **Falsification Conditions:** Reject if `Within-LP Macro r` and `Unseen X-en MAE` do not both improve over `v22_exp1` and `INLP`.
