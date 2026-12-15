# Final Pre-Submission Audit Report — CSCA-QE IEEE Paper

**Manuscript Audited:** `ieee_paper_materials/main.tex` (with `ieee_equations.tex`, `ieee_tables.tex`, `ieee_references.bib`, and `figures/`)  
**Backups Retained:** `ieee_paper_materials/main.tex.bak`, `ieee_paper_materials/main.tex.pre_final_audit.bak`, `ieee_paper_materials/ieee_tables.tex.bak`

---

## 1. 14-Point Pre-Submission Checklist

| # | Check | Status | Details & Evidence |
|---|---|---|---|
| 1 | Every equation referenced exists & has unique label | **PASS** | 14 unique equation labels (`eq:attn_pool`–`eq:total_loss`), 3 table labels, 3 figure labels; zero duplicate or missing `\eqref`/`\ref`. |
| 2 | Every equation agrees with verified code & config | **PASS** | Verified against `src/consistency_loss.py`, `src/regression_head.py`, `src/ranking_loss.py`, `adaptive_consistency_v21.py`, `language_ranking_v21.py`, `focal_loss_v21.py`, `model_v22.py`. |
| 3 | v1 ranking conditional same-language behavior | **FIXED & PASS** | Updated `main.tex` Sec. IV-D to state v1 conditionally restricts pairs to the same LP when present in the batch and falls back to cross-LP pairs otherwise (`src/ranking_loss.py:48-53`). |
| 4 | v2 ranking params vs v2.1/v2.2 params | **PASS** | v2 (`\Delta z > 0.25`, margin `0.20`) explicitly distinguished from v2.1/v2.2 (`\Delta z > 0.20`, margin `0.15`) in `main.tex` Sec. IV-D. |
| 5 | Adaptive consistency gradient flow (pointwise vs concordance) | **PASS** | Sec. IV-C states pointwise term updates sentence branch while `bad_probs.detach()` shields token head, and concordance updates only $\theta_g$. |
| 6 | Abstract results match main table & source files | **PASS** | `v2.2 Exp1` (`0.2956 ± 0.0221`, $\rho=0.2900 \pm 0.0112$, MAE\_cal `17.25 ± 0.19`, AUROC `0.5525 ± 0.0254`), `E1` (`0.1894`), `E7` (`0.3561`, MAE `18.60`), `E3` (`0.3880 -> 0.0850`), DA–BAD `r = -0.1331`, `Exp2` Unc $\rho = -0.0494$, `COMETKiwi` (`0.6698`). |
| 7 | 3-seed averages never confused with seed-42 | **PASS** | Abstract & Table II report `v2.2 Exp1` as 3-seed mean ± std; `v2.1` ablations & `v2.2 Exp2` clearly labeled `s42`; bootstrap $\Delta r$ in text explicitly states `on seed 42`. |
| 8 | Fixed vs calibrated BAD-F1 + AUROC & AUPRC | **FIXED & PASS** | Added `BAD-F1@0.50` and `AUPRC` columns to `tab:main_results` (`ieee_tables.tex`) and `AUPRC` (`0.4348 ± 0.0206` vs `0.3907`) to `main.tex` Sec. V. |
| 9 | Table values, dataset counts, sizes, subsets | **FIXED & PASS** | Fixed `tab:dataset_stats` column spec (`lrrrrrl`); all counts (`2,400`, `3,081`, `10,032`, `13,032`, `2,500`/`2,443`) match `verified_dump.txt`. |
| 10 | Every citation resolves & metadata checked | **PASS** | 16/16 citations in `main.tex` resolve to `ieee_references.bib`; zero unused keys; zero fabricated citations. |
| 11 | No placeholders, TODOs, or unsupported novelty claims | **PASS** | Zero TODOs/placeholders; honest framing of negative consistency/uncertainty findings; no SOTA claims. |
| 12 | Exact title & 4 KIET authors | **PASS** | Exact title preserved; authors: Krishnam, Krishna Varshney, Harshit, and Kushagra (`KIET Group of Institutions, Ghaziabad, Uttar Pradesh, India`); no invented emails. |
| 13 | IEEE formatting, sections, tables, figures, refs, ack | **FIXED & PASS** | Added 3 verified figures (`figures/v22_{architecture,ablation_comparison,language_performance}.png`) and `\section*{Acknowledgment}` to `main.tex`. |
| 14 | LaTeX compilation | **BLOCKED (ENV)** | `pdflatex`, `xelatex`, `lualatex`, and `latexmk` are **not installed** in the system PATH; PDF compilation could not be run locally. |

---

## 2. Remaining Issues by Severity

| Severity | Issue | Resolution / Next Action |
|---|---|---|
| **Minor (Env)** | Local LaTeX compiler (`pdflatex`/`xelatex`) unavailable | Upload `ieee_paper_materials/` (`main.tex`, `ieee_equations.tex`, `ieee_tables.tex`, `ieee_references.bib`, `figures/`) to Overleaf or compile with TeX Live/MiKTeX to verify zero LaTeX layout/overflow warnings. |
| **Minor (User Supply)** | Author email addresses omitted (per "do not invent email addresses") | Optionally add official KIET email addresses in `\IEEEauthorblockA{...}` before submission. |

**Submission-Readiness Verdict:** All **13 content, mathematical, statistical, citation, and formatting checks PASS** with backups preserved; **final PDF compilation** remains pending in an environment with LaTeX installed (Overleaf/TeX Live).
