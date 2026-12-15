# Mathematical Change Log — CSCA-QE Manuscript Correction

1. **v1 Consistency Equations (`src/consistency_loss.py:33-77`):**
   - *Added* explicit Eqs. `\eqref{eq:v1_consistency_vars}` and `\eqref{eq:v1_consistency}` defining masked token BAD density $\bar{p}_{\text{BAD}}^{\text{v1}}$, sentence degradation $\hat{e}^{\text{v1}} = 1 - \operatorname{clip}(\hat{y}/100, 0, 1)$, margin-tolerant Smooth L1 ($\text{slack}=0.05, \beta=0.1$), and pairwise concordance ($|\Delta\bar{p}| > 0.1$, margin $0.05$, weight $0.5$).
   - *Corrected gradient description:* Explicitly states neither branch is detached in v1; gradients flow into **both** the sentence regression head and token classification head.
2. **v2/v2.1/v2.2 Adaptive Consistency (`adaptive_consistency.py`, `adaptive_consistency_v21.py`):**
   - *Added* target-token mask $M_t^{\text{tok}}$ inside confidence weights $c_t = 2|\operatorname{sg}[p_t(\text{BAD})]-0.5|M_t^{\text{tok}}$ (Eq. `\eqref{eq:weighted_bad_density}`).
   - *Added* detached uncertainty attenuation $\operatorname{sg}[w_{\text{unc}}]$ and explicit concordance term $\mathcal{L}_{\text{conc}}^{\text{v2+}}$ (Eqs. `\eqref{eq:v2_cons_aux}`–`\eqref{eq:adaptive_consistency}`).
   - *Corrected gradient description:* Pointwise consistency updates the sentence regression branch while `bad_probs.detach()` protects the token head; the concordance term updates **only** $\theta_g$ because pair selection is nondifferentiable and $\bar{p}_w$ is detached.
3. **Regression Equations (`src/regression_head.py`, `model_v2.py`, `model_v22.py`):**
   - *Separated* v1 raw `[0,100]` Smooth L1 (`E1–E4`, Eq. `\eqref{eq:v1_smoothl1}`) and raw `[0,100]` Heteroscedastic NLL (`E5`, $s \in [-4.6, 6.9]$, Eq. `\eqref{eq:v1_nll}`) from v2+ normalized `[0,1]` Smooth L1 (`v2.2 Exp1`, Eq. `\eqref{eq:v2_smoothl1}`) and normalized `[0,1]` Heteroscedastic NLL (`E6/E7`, `v2.1-D`, `v2.2 Exp2`, $s \in [-5.0, 5.0]$, Eq. `\eqref{eq:hetero_nll}`).
4. **Ranking Equations (`src/ranking_loss.py`, `improved_ranking.py`, `language_ranking_v21.py`):**
   - *Separated* v1 raw DA pairwise ranking ($|y_i-y_j|\ge 5.0$, margin $2.0$, Eq. `\eqref{eq:v1_rank}`) from v2+ strictly **within-language-pair** z-score ranking (Eq. `\eqref{eq:within_lp_rank}`: v2 gap $>0.25$, margin $0.20$; v2.1/v2.2 gap $>0.20$, margin $0.15$).
5. **Manuscript Integration (`ieee_paper_materials/main.tex`):**
   - Restored approved title, four authors (Krishnam, Krishna Varshney, Harshit, Kushagra) with `KIET Group of Institutions, Ghaziabad, Uttar Pradesh, India` (no invented emails), and integrated complete IEEE sections backed up from `main.tex.bak`.
