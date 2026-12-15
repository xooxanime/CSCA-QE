# Research Gap Database (Section 5)

Every candidate gap below is audited against both independent literature and our frozen empirical experiments (`Exp A`, `Exp B`, `Exp C`).

---

## Gap 1: Confident-When-Wrong Uncertainty Collapse Under Unseen-Direction Shift
- **Status:** **Experimentally Demonstrated Limitation** (Literature + Our `Exp B`)
- **Exact Problem:** Heteroscedastic and evidential regression heads in multilingual QE become *more* confident (lower predicted $\hat{\sigma}$) on unseen reverse directions (`X-en`) where actual error more than doubles (`MAE 14.64 -> 34.38`; `ne-en MAE = 44.13`), yielding negative uncertainty-error correlation (`Unc_Err_Spearman = -0.0933` on `X-en`) and inverted risk-coverage curves (`AURC = 20.01`, rising error at 30% coverage).
- **Supporting Papers:** Ovadia et al. (NeurIPS 2019); Zerva et al. (EMNLP 2022); Zerva & Martins (TACL 2024); Amini et al. (NeurIPS 2020).
- **Existing Solutions:** Deep Ensembles, MC Dropout, post-hoc Conformal Prediction (Zerva & Martins 2024), Mondrian Conformal Prediction (Vovk 2005).
- **Why Existing Solutions Remain Insufficient:** Post-hoc marginal conformalization under-covers shifted subgroups; Mondrian conformalization requires labeled calibration samples from every test group (`X-en` has zero training/cal labels in zero-shot deployment); Deep Ensembles cost $M\times$ compute and still conflate global score range with local adequacy.
- **Scientific Importance:** High — silent catastrophic errors (`MAE > 40`) without abstention make low-resource QE unsafe for MT routing or human-in-the-loop APE.
- **Potential Architectural Mechanism:** Latent distance-aware + evidence-coupled reliability estimation that bounds epistemic confidence by cross-lingual alignment density rather than unconstrained MLP variance logits.
- **Falsifiable Hypothesis:** Coupling reliability prediction to source-target evidence sufficiency and latent manifold distance will flip `X-en` `Unc_Err_Spearman` from negative (`-0.0933`) to significantly positive (`> +0.25`) and reduce `Excess_AURC` on `X-en` by $>25\%$ without `X-en` labels.
- **Minimum Validating Experiment:** Evaluate AURC, `Excess_AURC`, and `Unc_Err_Spearman` separately on `Seen (en-X)` and `Unseen (X-en)` on `Full2443` against `E5_Uncertainty` and `v22_exp2`.

---

## Gap 2: Lack of Test-Time Source-Target Evidence Sufficiency Estimation
- **Status:** **Experimentally Demonstrated Limitation + Unexplored Capability** (Our `Exp C` + Ethayarajh et al. 2022)
- **Exact Problem:** Current QE architectures cannot tell whether they have sufficient cross-lingual source-target alignment evidence to judge a translation. In `Exp C`, deleting 50% or 100% of the source sentence **reduces** predicted uncertainty (`0.140 -> 0.124 -> 0.116`) while inflating predicted DA (`75.69 -> 82.71`), and shuffling or negating the source produces near-zero uncertainty change (`+0.007` / `+0.002`).
- **Supporting Papers:** Ethayarajh et al. (ICML 2022, PVI); Guerreiro et al. (EACL 2023, Hallucinations); Behnke et al. (ACL 2022); Zerva et al. (WMT 2024).
- **Existing Solutions:** Pointwise $\mathcal{V}$-Information (PVI), BERTScore token matching (Zhang et al. 2020), word-level OK/BAD heads (COMETKiwi, xCOMET).
- **Why Existing Solutions Remain Insufficient:** PVI requires the ground-truth label $Y$ at evaluation time; BERTScore measures symmetric token similarity without calibrated abstention; word-level BAD-token density has near-zero correlation with DA (`r = -0.1062` in our data) and is uncalibrated on unseen scripts.
- **Scientific Importance:** Very High — distinguishes *low translation quality* from *insufficient cross-lingual grounding* (omissions, unseen scripts, truncated/noisy sources).
- **Potential Architectural Mechanism:** Explicit bidirectional cross-attention coverage & alignment-sufficiency bottleneck that decomposes token-level source-to-MT coverage, MT-to-source coverage, and residual unaligned mass to drive an evidence-based abstention/reliability gate.
- **Falsifiable Hypothesis:** Under controlled source-deletion (`50%`, `100%`), source-shuffling, and contradiction probes, an evidence-sufficiency module will monotonically increase abstention/unreliability scores ($\Delta u > 0$, $p < 0.001$) while preserving `Seen_r` on intact inputs.
- **Minimum Validating Experiment:** Run the 6-condition `Exp C` perturbation suite on `Probe300` and measure monotonicity of reliability/sufficiency drop vs `v22_exp2` and `SNGP` baselines.

---

## Gap 3: Non-Identifiability Between Language-Pair Score Priors and Translation Quality
- **Status:** **Established + Experimentally Demonstrated Limitation** (Zhao et al. 2019 + Fomicheva & Specia 2019 + Our `Exp A`)
- **Exact Problem:** Multilingual QE encoders strongly encode LP identity (`59.68%` 9-class probe accuracy; LP explains `+8.45%` residual `|Error|` variance beyond DA), yet true DA distributions shift across LPs (`en-X` mean `70.09` vs `X-en` `47.20`, `ne-en = 36.40`). Blindly erasing LP identity (DANN/INLP) violates Zhao et al.'s (2019) lower bound, whereas leaving it entangled causes `MAE = 39.55–44.26` on unseen `X-en` and Simpson's Paradox in pooled $r$.
- **Supporting Papers:** Zhao et al. (ICML 2019); Fomicheva & Specia (WMT 2019); Pires et al. (ACL 2019); Sagawa et al. (ICLR 2020).
- **Existing Solutions:** DANN (Ganin 2016), INLP (Ravfogel 2020), GroupDRO (Sagawa 2020), MAD-X (Pfeiffer 2020).
- **Why Existing Solutions Remain Insufficient:** DANN/INLP destroy quality-predictive variance correlated with LP; GroupDRO cannot handle unseen test groups (`X-en`); MAD-X needs target-language unlabeled adapter training.
- **Scientific Importance:** High — explains why `v2.1/v2.2` improvements in within-LP `Macro_r` failed to translate to calibrated cross-lingual predictions.
- **Potential Architectural Mechanism:** Factorized **LP-invariant relative adequacy** (within-pair ranking / centered quality evidence) paired with an **explicit, uncertainty-bounded group prior/offset** that defaults to high epistemic uncertainty when test LP falls outside training LP support.
- **Falsifiable Hypothesis:** Separating relative adequacy from LP-conditional baseline calibration improves within-LP `Macro_r` and prevents silent overconfident extrapolation on unseen `X-en`.
- **Minimum Validating Experiment:** Compare within-LP `Macro_r`, `Seen_r`, `Unseen_r`, and `Unseen MAE` against `v22_exp1` and INLP/DANN baselines.

---

## Gap 4: Absence of Label-Free Subgroup Calibration Guarantees for Zero-Shot Directions
- **Status:** **Established Limitation** (Vovk 2005; Barber et al. 2023; Zerva & Martins 2024; Gibbs et al. 2025)
- **Exact Problem:** Standard split conformal prediction only guarantees marginal coverage, while Mondrian/group-conditional conformal prediction requires labeled calibration examples from every test language pair—unavailable in zero-shot `X-en` QE.
- **Supporting Papers:** Vovk et al. (2005); Barber et al. (2023); Zerva & Martins (TACL 2024); Gibbs et al. (2025).
- **Existing Solutions:** Split Conformal Prediction, Conformalized Quantile Regression (Romano et al. 2019), Adaptive Conformal Inference (Gibbs & Candès 2021).
- **Why Existing Solutions Remain Insufficient:** Marginal conformal intervals built on `en-X` (`MAE ~15`) severely under-cover `X-en` (`MAE ~34`).
- **Potential Architectural Mechanism:** Covariate-continuous conformalized reliability using **test-time evidence sufficiency + latent LP-distance** as the nonconformity scaling function $\hat{\sigma}(x)$ so interval width expands automatically for zero-shot directions without target-LP labels.
- **Falsifiable Hypothesis:** Scaling conformal residuals by evidence-sufficiency + manifold-distance reduces worst-group coverage gap on unseen `X-en` compared to homoscedastic or heteroscedastic conformal baselines.
- **Minimum Validating Experiment:** Calibrate conformal quantiles on `val.parquet` (`en-X` only) and test empirical 90% coverage per-LP on `Full2443` (`en-X` and `X-en`).
