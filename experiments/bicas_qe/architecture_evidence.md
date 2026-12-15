# Architecture-Level Evidence Report (Phase I)

Before any implementation of `BICAS-QE`, we tested whether the proposed architectural capability is genuinely missing in frozen `MiniLM-L12` (`v22_exp1_s42`, `v22_exp2_s42`), `E5`, `Mahalanobis LP-OOD`, and `Frozen RBF-GP`.

## 1. Representation & Reliability Evidence Summary
1. **Pooled-Space OOD Detectors (`Mahalanobis`, `Frozen RBF-GP`) Detect Language-ID, Not Within-LP Risk:**
   - Both achieve positive *overall* Spearman (`+0.0664`, `+0.0847`) solely by separating `en-X` from `X-en`.
   - Inside `Unseen (X-en)`, both are **negatively** correlated with error (`-0.1348`, `-0.1048`) and worsen selective `MAE` (`31.81 -> 35.72` / `34.47` at 30% coverage).
2. **Native Heteroscedastic Uncertainty (`v22_exp2`) Collapses Under Shift:**
   - Confident when wrong on `X-en` (`Unc_Err_Spearman = -0.0933`, `Excess_AURC = 17.91`, `ne-en MAE = 44.13`), and becomes *more* confident when 50%–100% of the source is deleted (`13.985 -> 12.381 -> 11.648`).
3. **Frozen Bidirectional Alignment Probes Split Sharply:**
   - **Disproved Component:** Raw max-cosine omission (`Frozen_BiAlign_Omit`) **fails** on natural `Full2443` (`Overall -0.2428`, `Unseen -0.1257`) and **fails** on `Partial_Src_50pct` (`0.2319 -> 0.1722`).
   - **Supported Component:** Normalized bidirectional attention entropy (`Frozen_BiAlign_Entropy`) achieves positive within-group `Unc_Err_Spearman` in **both** `Seen (+0.0752)` and `Unseen (+0.0685)`, excels on `ne-en (+0.1904)` and `si-en (+0.1161)`, monotonically reduces selective `MAE` inside both `Seen (14.36 -> 13.00)` and `Unseen (31.81 -> 29.68)`, and responds monotonically to `Partial_Src_50pct (0.8829 -> 0.8982)`, `Source_Deletion_100pct (3.3593)`, and `Source_Shuffled (0.9165)`.
4. **Residual Complementarity:**
   - `Frozen_BiAlign_Entropy` fails when `Seen` and `Unseen` are pooled (`Overall -0.2451`) because it lacks **between-group shift awareness** (which `RBF-GP` / `Mahalanobis` captures!).
   - Thus, **within-LP alignment entropy** and **between-group latent distance** solve **orthogonal** parts of the reliability problem.
