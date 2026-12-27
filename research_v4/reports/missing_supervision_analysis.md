# Phase 2: Missing Supervision Research Analysis

**Files:** [missing_label_statistics.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/missing_label_statistics.csv), [missing_label_by_source.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/missing_label_by_source.csv).

---

## 1. Is Missing Token Supervision (`wtag`) Random? **NO — It Is Severely Biased**

1. **Language-Pair Confounding:** `en-gu` and `en-te` have **0.00%** `wtag` across **all** splits (`raw_train`, `proc_train`, `val`, `test`), while `en-hi` (`6.67%`), `en-ta` (`9.98%`), `en-mr` (`14.59%`), and `en-ml` (`26.07%`) vary 4× in `raw_train`.
2. **Dataset-Source Confounding:** In `raw_train` (`87,253` rows), `wtag` comes **exclusively** from `alope-rl` subsets (`8,761` rows = `10.04%`); `wmt-qe-da` and `domain-qe` have `0.00%` `wtag`.
3. **Quality-Score Selection Bias (`p < 1e-100`):** Segments with `wtag` have **10–13 points lower human DA** than unlabeled segments:
   - `raw_train`: `67.94` (`wtag`) vs `78.81` (no `wtag`)
   - `proc_train`: `70.66` vs `80.41`
   - `val`: `61.19` vs `73.85`
4. **Length & Post-Edit Bias:** In `en-hi`, `wtag` segments are ~8.5 words longer (`28.86` vs `20.41` in `raw_train`); `wtag` only exists when `post_edit` is present (`wtag_given_nope_pct = 0.00%`).

**Implication:** A simple missing-label mask fixes the *zero-density bug*, **but does not fix selection bias**: the token head is trained only on lower-quality, `alope-rl`-sourced segments in 4 of 6 languages!

---

## 2. Controlled Label-Missingness Experiment Design (Not Executed)

- **Source Pool:** Filter `raw_train` to the `8,761` rows that have *both* `da_mean` and `wtag` (all 4 `wtag`-annotated languages), keeping sentence-level supervision (`da_mean`) and full `val.parquet` fixed.
- **Retained Token-Annotation Ratios:** `100%`, `75%`, `50%`, `40%`, `25%`, `10%`, `0%`.
- **Two Masking Regimes:**
  1. *Random masking:* Uniformly drop `wtag` across all 4 languages.
  2. *Language-dependent masking:* Drop `wtag` disproportionately from `en-mr`/`en-ta` (mimicking natural IndicQE-APE missingness).
- **Goal:** Separate the effect of *missingness rate* from *language/quality selection bias* under corrected masking (`R5`).
