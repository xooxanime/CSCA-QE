# Related Work Map: Positioning CSCA-QE Against the Field

| Research Axis | Established State of the Art | What CSCA-QE Currently Does | Honest Overlap & Gap |
| :--- | :--- | :--- | :--- |
| **Multitask Sentence + Token QE** | OpenKiwi (2019), COMETKiwi (2022), xCOMET (2024) | Shared MiniLM-L12 + Sentence Head + Token Head | **100% Overlap** in basic multitask paradigm, with a much weaker backbone (118M vs 560M–10.7B). |
| **Cross-Signal Consistency** | xCOMET uses 2-stage curriculum; IndicQE-APE flags signal conflicts | `SmoothL1(sqrt(bad_density), 1 - DA/100)` | **Flawed Assumption**: Ground-truth `r(DA, bad_ratio) = -0.133` in train and `-0.039` in `en-ta`. Token density != DA degradation. |
| **Zero-Shot / Cross-Lingual Transfer** | ALOPE (LoRA), Chang et al. (mean-centering), Zerva (WMT24) | Within-batch `z`-score ranking / LP-balanced sampling | **Unsolved**: `ne-en` (`36.4`) and `si-en` (`51.1`) suffer 25–40 pt offset shift when trained only on `en-X` (`76.1`). |
| **Fluency / Partial Input Bias** | Behnke et al. (2022), Contrastive QE (2022), OTTAWA (2024) | Not modeled | **Major Gap**: MiniLM predicts `75–85` on low-quality `ne-en`/`si-en` largely from target fluency. |
| **Uncertainty & Calibration** | Glushkova et al. (2021), Zerva & Martins (TACL 2024) | Heteroscedastic NLL (`0.5*exp(-s)*err^2 + 0.5*s`) | **Broken in CSCA-QE**: NLL collapsed `s -> -5.0`, hurt AUROC (`0.48`), and gave `Unc Spearman = -0.049`. |
