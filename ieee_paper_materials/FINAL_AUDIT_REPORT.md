# Final Scientific Correction & Pre-Submission Audit Report — CSCA-QE

**Git Status:** Not a Git repository (`fatal: not a git repository`).  
**Backups Created:** `ieee_paper_materials/backups_20261210/{main.tex,ieee_equations.tex,ieee_tables.tex,ieee_references.bib}`  
**Submission Archive:** `ieee_paper_materials_submission.zip`

---

## 1. Check-by-Check Audit Classification (`PASS` / `FIXED` / `BLOCKED` / `FAIL`)

| # | Audit Item | Classification | Verification Evidence |
|---|---|---|---|
| 1 | **v1 Consistency Equation & Sign Convention** (`src/consistency_loss.py:33-77`) | **PASS** | `target_sign = -torch.sign(p_bar_diff)` (`line 73`), `F.relu(-target_sign * score_diff / 100.0 + 0.05)` (`line 75`) simplifies to `+\operatorname{sign}(\bar p_i - \bar p_k)\frac{\hat y_i - \hat y_k}{100} + 0.05`, matching Eq. `\eqref{eq:v1_consistency}` exactly. Also verified: `|\Delta\bar p| > 0.1`, `slack = 0.05`, `beta = 0.1`, `concordance_weight = 0.5`, and **neither** branch is detached. |
| 2 | **Bootstrap Significance Claims** (`analyze_and_plot_v22.py:53-83, 165-187`) | **FIXED** | `B = 5,000` stratified paired bootstrap resamples; `p_r = np.mean(delta_r_boots <= 0.0)` gives `0.0000` (`0/5,000` exceedances), so $p < 10^{-4}$ was **unsupported** at $B=5,000$ resolution. Removed $p < 10^{-4}$ from `main.tex` Abstract and Sec. V; replaced with exact `95% CI [0.0470, 0.1161]`, `0/5,000` resamples, Holm-Bonferroni significance, and explicit `seed 42` attribution. |
| 3 | **3-Seed Metrics & Seed-42 Ablation Distinction** (`v22_experiment_registry.csv`) | **FIXED** | Verified all 3-seed means ± sample std (`ddof=1`): `r=0.2956±0.0221`, `\rho=0.2900±0.0112`, `MAE_raw=18.75±0.39`, `MAE_cal=17.25±0.19`, `Macro r=0.2766±0.0486`, `BAD-F1@0.50=0.0775±0.1040`, `BAD-F1_cal=0.5430±0.0278`, `AUROC=0.5525±0.0254`, `AUPRC=0.4348±0.0207` (fixed `0.0206 -> 0.0207` in `main.tex`). Labeled all rows in `tab:ablations` (`ieee_tables.tex`) explicitly with `(s42)`. |
| 4 | **Fixed vs. Calibrated BAD-F1 + AUROC & AUPRC** | **PASS** | Verified `v22_exp2` (`BAD-F1@0.50=0.0003`, `Cal=0.5304`, `AUROC=0.4807`, `AUPRC=0.3907`) and `v22_exp1` (`0.0775±0.104`, `0.5430±0.028`, `0.5525±0.025`, `0.4348±0.021`). |
| 5 | **Scientific Interpretation & Causal Caution** | **FIXED** | Removed unsupported causal claim that high mean DA (`76.09`) caused `E3` BAD-F1 drop; adopted exact cautious phrasing (`0.3880 -> 0.0850` interference). Framed `Exp1` vs `Exp2` strictly as a multi-component configuration comparison, and scoped `Exp2` uncertainty failure (`-0.0494`, `66.8%` coverage) to `seed 42`. |
| 6 | **Regression, Token, Adaptive Consistency, Ranking, Total Loss** | **PASS** | Verified `E1–E4` (raw Smooth L1 $\beta=2.0$), `E5` (raw NLL $s\in[-4.6,6.9]$), `v22_exp1` (norm Smooth L1), `E6/E7/V21-D/Exp2` (norm NLL $s\in[-5.0,5.0]$); `OK=0, BAD=1, ignore=-100`, CE `[1.0,3.5]`, Focal $\alpha_1=0.65,\gamma=2.0$; `bad_probs.detach()`, `M_t^tok`, `sqrt`, `sg[w_unc]`, gate $\theta_g$, and concordance updating only $\theta_g$; v1 conditional LP ranking vs v2 (`\Delta z>0.25, 0.20`) vs v2.1/v2.2 (`\Delta z>0.20, 0.15`). |
| 7 | **Dataset Counts & Model Backbones** | **PASS** | Verified `2,400` train (`2,167` DA, `960` `wtag`), `3,081` val (`3,050` DA), `13,032` challenge, `2,500` matched UIDs (`2,443` DA: `1,867` `en-X`, `576` `X-en`); `MiniLM-L12` (`v1/v2.1/v2.2`), `XLM-R-Base` (`E6/E7`, 3 epochs in JSON), `InfoXLM-Large` (`COMETKiwi`). |
| 8 | **Bibliography Audit (`ieee_references.bib`)** | **FIXED** | All 16 citations resolve; zero unused keys. Verified `kanojia2026indicqe` as `arXiv:2608.16344` and added `eprint`, `archivePrefix`, and canonical URL. |
| 9 | **Figures, Authors, Title, & IEEE Formatting** | **PASS** | Exact title and 4 KIET authors preserved without invented emails; `figures/v22_{architecture,ablation_comparison,language_performance}.png` exist and are included; `20` unique labels, `0` missing refs/cites/TODOs. |
| 10 | **LaTeX Compilation** | **BLOCKED** | No local TeX compiler (`pdflatex`/`xelatex`/`lualatex`/`latexmk`) is installed in `PATH`. See Overleaf instructions below. |

---

## 2. Record of Changed Files
1. `ieee_paper_materials/main.tex` — Fixed bootstrap p-value claim (removed $p<10^{-4}$), fixed AUPRC std (`0.0206 -> 0.0207`), corrected v1 `E3` causal wording, framed `Exp1` vs `Exp2` as configuration comparison, scoped `Exp2` uncertainty failure to seed 42.
2. `ieee_paper_materials/ieee_tables.tex` — Added explicit `(s42)` labels to all rows in `tab:ablations`.
3. `ieee_paper_materials/ieee_references.bib` — Added verified `arXiv:2608.16344` metadata to `kanojia2026indicqe`.
4. `ieee_paper_materials/FINAL_AUDIT_REPORT.md` & `UNRESOLVED_ISSUES.md` — Created final audit records.

---

## 3. Overleaf Compilation Instructions
1. Upload `ieee_paper_materials_submission.zip` directly in Overleaf (**New Project $\to$ Upload Project**).
2. Set **Compiler** to `pdfLaTeX` and **Main document** to `ieee_paper_materials/main.tex` (or move contents to project root so `figures/`, `ieee_tables.tex`, `ieee_equations.tex`, and `ieee_references.bib` resolve relative to `main.tex`).
3. Compile twice to resolve BibTeX (`IEEEtran.bst`) and `\eqref`/`\ref` cross-references, and inspect the Overleaf log for any `Overfull \hbox` warnings in `tab:main_results`.
