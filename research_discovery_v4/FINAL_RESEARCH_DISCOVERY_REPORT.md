# FINAL RESEARCH DISCOVERY REPORT — DEVIL MODE 4.0

**Project:** CSCA-QE (Multilingual Indic MT Quality Estimation)  
**Discovery Scope:** Zero-training empirical audits (`Exp A`, `Exp B`, `Exp C`) + 65-paper literature & collision audit + 15 architectural candidates + 4-reviewer hostile review.

---

## Executive Answers to All 15 Section-16 Questions

### 1. What are the most important unsolved problems in multilingual QE?
1. **Confident-When-Wrong Uncertainty Collapse Under Zero-Shot Direction Shift:** Heteroscedastic uncertainty models become *more* confident on unseen `X-en` even as error more than doubles (`MAE 14.64 -> 34.38`, `ne-en = 44.13`, `Unc_Err_Spearman = -0.0933`).
2. **Absence of Test-Time Source-Target Evidence Sufficiency:** Models cannot tell when they lack sufficient cross-lingual evidence—deleting 50%–100% of the source *decreases* predicted uncertainty (`0.140 -> 0.116`) while inflating predicted DA (`75.69 -> 82.71`).
3. **Non-Identifiability of LP Score Priors vs. Quality Evidence:** `LP` identity strongly predicts residual error (`+8.45%` $R^2$ beyond DA), yet blind LP erasure violates Zhao et al. (ICML 2019) because true DA differs across directions (`70.09` vs `47.20`).

### 2. Which problems are supported by independent literature?
- **LP-shift & evaluation pitfalls:** Fomicheva & Specia (2019), WMT23/WMT24 QE (Blain 2023; Zerva 2024), IndicQE-APE (Kanojia 2026), Zhao et al. (ICML 2019).
- **Uncertainty failure under shift & missing subgroup conformal guarantees:** Ovadia et al. (NeurIPS 2019), Zerva et al. (EMNLP 2022), Zerva & Martins (TACL 2024), Vovk et al. (2005), Gibbs et al. (2025).
- **Usable evidence & hallucinations:** Ethayarajh et al. (ICML 2022, PVI), Guerreiro et al. (EACL 2023), Behnke et al. (ACL 2022).

### 3. Which problems are supported by our own empirical evidence?
- **All three (`Exp A`, `Exp B`, `Exp C`)** in `research_discovery_v4/empirical_experiment_results/`:
  - `Exp A`: `en-X` vs `X-en` has a `22.89`-point DA mean gap; LP adds `+0.0845` $R^2$ (`0.5776 -> 0.6621`) to residual `|Error|`.
  - `Exp B`: `v22_exp2` has `Unc_Err_Spearman = -0.0933` on `X-en` and inverted `AURC = 20.01` (`MAE` rises from `19.29` at 100% coverage to `21.32` at 30% coverage); `E5_Uncertainty` fails within individual LPs (`en-te: -0.3022`, `ne-en: -0.0096`).
  - `Exp C`: Deleting 50% or 100% of source lowers `Unc_Mean` (`0.140 -> 0.124 -> 0.116`); negating or shuffling source barely moves uncertainty (`+0.002` / `+0.007`).

### 4. What can current QE architectures not adequately represent?
**Test-time source-target evidence sufficiency**—a structured, directional measure of whether cross-lingual token alignments actually support a confident quality judgment—coupled to **conditional reliability and abstention** under unseen-language shift.

### 5. What is the strongest architecture-level research gap?
**Test-time, label-free Evidence Sufficiency & Conditional Reliability** (`Gap 1 + Gap 2`): building a compact QE architecture that knows *when its cross-lingual evidence is insufficient* (missing source content, unseen scripts, contradictory/unaligned spans) and abstains or widens intervals accordingly, rather than outputting silent overconfident errors.

### 6. What is the closest existing architecture?
- **COMETKiwi** (Rei et al., WMT 2022) / **xCOMET** (Guerreiro et al., TACL 2024) for cross-encoder QE.
- **Zerva & Martins (TACL 2024)** for conformalized MT evaluation.
- **SNGP** (Liu et al., NeurIPS 2020) for distance-aware uncertainty, and **PVI** (Ethayarajh et al., ICML 2022) for usable predictive evidence.

### 7. What exactly is different in our top candidate (`BICAS-QE`)?
Instead of flat `[CLS]`/scalar-mix pooling (COMETKiwi) or input-space distance alone (SNGP), `BICAS-QE` computes a **differentiable bidirectional source$\leftrightarrow$MT alignment matrix**, extracts **unaligned omission/addition residuals and alignment entropy**, and feeds them into a **self-supervised test-time Evidence Sufficiency Gate $S(x)$** that directly scales conditional uncertainty and drives selective abstention.

### 8. What new computational capability is introduced?
**Self-supervised test-time evidence sufficiency estimation** that distinguishes *low translation quality* from *insufficient cross-lingual grounding* in a single forward pass without needing ground-truth $Y$ (unlike PVI) or target-LP calibration labels (unlike Mondrian conformal).

### 9. How can the capability be experimentally validated?
1. **Non-circular natural shift test (`Full2443`):** `Unc_Err_Spearman`, `AURC`, and `Excess_AURC` evaluated **within** each LP and on unseen `X-en`, compared against `SNGP` and `Mahalanobis LP-OOD` baselines.
2. **Controlled `Exp C` perturbation suite (`Probe300`):** Monotonic drop in $S(x)$ under 50% deletion, 100% omission, and source shuffling.
3. **Label-free conformal calibration (`val.parquet` $\to$ `Full2443`):** Per-LP 90% empirical coverage on unseen `X-en`.

### 10. What are the strongest competing methods?
`MiniLM + SNGP` (`EC-SNGP-QE`), `Behnke et al. (ACL 2022)` semantic-divergence multitask, `Zerva & Martins (2024)` + `Gibbs et al. (2025)` localized conformal (`CG-ConfQE`), and `COMETKiwi` (560M external upper bound).

### 11. Which candidate has the strongest originality potential?
**`C11: BICAS-QE`** (Weighted score `8.52/10`, Collision Tier `4–5`), followed by **`C14: EIB-SR`** (`7.92/10`, Tier `4`).

### 12. Which candidate is experimentally feasible?
**All Top 5 (`BICAS-QE`, `EIB-SR`, `DSF-QE`, `EC-SNGP-QE`, `CG-ConfQE`)** fit comfortably on a `MiniLM-L12` (`118M`) backbone with `<10%` parameter/FLOP overhead (~15–20 min/seed on 1 GPU). `CG-ConfQE` runs post-hoc on CPU in seconds.

### 13. Which candidate should we investigate first?
Start with **`BICAS-QE` paired with `CG-ConfQE` post-hoc calibration**, benchmarked strictly against **`EC-SNGP-QE`** and a **`Mahalanobis LP-OOD`** baseline on natural `Full2443` (`en-X` and `X-en`).

### 14. What would cause a reviewer to reject the novelty claim?
1. **Circularity:** If `BICAS-QE` only improves on synthetic `Exp C` perturbations but fails to beat `SNGP` or `Mahalanobis LP-OOD` on **natural `X-en` within-LP `Excess_AURC`**.
2. **Between-group illusion:** If overall `AURC` improves only because the model flags *all* `X-en` inputs uniformly rather than ranking reliability *within* `X-en` and `en-X`.
3. **Morphological bias:** If `1 - max_j A_ij` unfairly penalizes agglutinative Dravidian languages (`ta/ml/te`).

### 15. Should CSCA-QE evolve into this new architecture or redefine the research problem?
**Redefine the research problem and evolve CSCA-QE accordingly.** Three separate Devil Mode audits have now shown that CSCA-QE's original premise (binary BAD-token density consistency + pooled $r$) is weak (`r = -0.1062`), and `v22_exp2` uncertainty collapses on unseen directions (`-0.0933`). Pivoting CSCA-QE to **Evidence-Sufficient Conditional Reliability (`BICAS-QE`)**—evaluated strictly via **within-LP `Macro_r`**, **per-LP `Excess_AURC`**, and **subgroup conformal coverage**—gives the project a genuinely defensible, high-impact ACL/EMNLP/TACL research contribution.
