# Unresolved Issues (`UNRESOLVED_ISSUES.md`)

Only items that cannot be resolved from available repository files or local tooling are listed below:

1. **Local PDF Compilation (`BLOCKED` — Environment Tooling):**
   - `pdflatex`, `xelatex`, `lualatex`, and `latexmk` are not installed on this machine, so final PDF compilation and visual inspection of `Overfull \hbox` / float placement could not be executed locally.
2. **Author Email Addresses (Optional User Input):**
   - Per strict non-fabrication rules, author email addresses were not invented. Add official KIET email addresses in `\IEEEauthorblockA{...}` in `ieee_paper_materials/main.tex` if required by the target IEEE conference template.
3. **v1 `E1`/`E2`/`E5` Config Epoch Mismatch (Historical Artifact):**
   - `configs/{baseline,consistency,full_model}.yaml` specify `epochs: 2, max_length: 96`, whereas `experiments/csca_qe_v22/v22_comparison.csv` lists `5` epochs for `E1/E2/E5`. `tab:main_results` retains `5` as recorded in `v22_comparison.csv` since v1 training logs are not re-executed.
4. **v1 `E3`/`E4` Macro Pearson $r$ & `v2.1` Uncalibrated `BAD-F1@0.50`:**
   - Not logged in `results/final_comparison.csv` or `experiments/csca_qe_v21/results/*_metrics.json`; reported honestly as `N/A`.
