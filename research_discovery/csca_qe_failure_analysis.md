# CSCA-QE Failure Analysis: Challenging Every Assumption (v1 → v2.2)

## 1. Verified Historical Observations (Independently Audited)

All metrics below were independently verified against the repository's CSV/JSON artifacts and `data/processed/*.parquet` on the matched 2,500-example challenge slice (`2,443` valid DA instances):

| Version / Run | Backbone | Epochs | Pooled $r$ | Macro-$r$ | Cross-Lingual $r$ | Cal. BAD-F1 | Token AUROC | Unc. Spearman |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CSCA-QE v1 (E5) | MiniLM-L12 | 5 | `0.3176` | `0.2947` | `+0.3268` | `0.2984` | — | `0.1937` |
| CSCA-QE v2 (E6) | XLM-R-Base | 5 | `0.3370` | `0.3789` | `+0.1755` | `0.5246` | — | `0.1789` |
| CSCA-QE v2.1 (A2, 3 seeds) | MiniLM-L12 | 3 | `0.2200 ± 0.0299` | `0.2763` | `-0.0923` | `0.5569 ± 0.0176` | `0.5612` | `0.0000` |
| CSCA-QE v2.1 (D Full, s42) | MiniLM-L12 | 3 | `0.1804` | `0.3031` | `-0.2112` | `0.5674` | `0.4752` | `0.0177` |
| CSCA-QE v2.2 (Exp1, 3 seeds) | MiniLM-L12 | 2 | `0.2956 ± 0.0221` | `0.2766 ± 0.0487` | `+0.2630 ± 0.0460` | `0.5430 ± 0.0278` | `0.5525 ± 0.0254` | `0.0000` |
| CSCA-QE v2.2 (Exp2 Full, s42) | MiniLM-L12 | 2 | `0.1971` | `0.2751` | `-0.1350` | `0.5304` | `0.4807` | `-0.0494` |

---

## 2. Answering the 8 Diagnostic Questions

### Q1. Why do simpler models (`v22_exp1`, `v21_a2`) outperform more complicated variants (`v21_d`, `v22_exp2`)?
1. **Unbounded Heteroscedastic NLL Collapse**: In `v22_exp2_full_csca`, `Reg` loss dropped to `-1.7014` (`Tot = -42.378`) because `0.5 * exp(-s) * err^2 + 0.5 * s` incentivizes driving `s` toward `-5.0` when `err^2` is small on `en-X` training pairs. That creates huge gradient magnitude spikes that destabilize the shared MiniLM-L12 encoder, dropping Pooled $r$ from `0.2708` to `0.1971` and Token AUROC from `0.5774` to `0.4807`.
2. **Task Interference in 118M MiniLM-L12**: With only 384 hidden dimensions and 2,400 training rows, adding 4 competing loss terms (regression, token Focal/CE, consistency, ranking) causes destructive gradient interference.

### Q2. Why is token-level discrimination weak (AUROC `0.47–0.58`)?
1. **Threshold Artifact Disguised as High F1**: In `v21_d` (`AUROC = 0.4752`, worse than random `0.50`!), `BAD-F1 = 0.5674` occurred only at `th = 0.20` (the bottom of the grid), where predicting nearly every token as `BAD` yields ~100% recall against a ~39.6% BAD base rate.
2. **Subword-to-Word Alignment & Capacity Limit**: `MiniLM-L12` is a sentence-embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) pretrained with **mean-pooled sentence contrastive objectives**, NOT token-level masked language modeling or cross-lingual alignment! Its token-level hidden states are weak for fine-grained morphological `OK/BAD` tagging in agglutinative Indic scripts (`ta`, `ml`, `te`).

### Q3. Why does consistency learning sometimes damage performance?
**Crucial Ground-Truth Discovery**: We directly measured the correlation between human `da_mean` and ground-truth `bad_ratio` (`#BAD / #tokens`) in `data/processed/*.parquet`:
- `train.parquet` (`n = 960` with both `da_mean` and `wtag`): **`r(da_mean, bad_ratio) = -0.1331`** (and 1,440/2,400 rows lack one of the two labels!).
- `val.parquet` (`n = 662`): **`r(da_mean, bad_ratio) = -0.1062`**.
- `challenge.parquet` (`n = 3,181`): **`r(da_mean, bad_ratio) = -0.2509`**, and for **`en-ta` (`n = 1,052`), `r = -0.0388` (effectively ZERO!)**.
**Implication**: CSCA-QE's core assumption—that token error density $\sqrt{\bar{d}}$ maps monotonically to sentence quality degradation $(1 - \text{DA}/100)$—is **empirically falsified by the ground-truth data**. A single critical negation/hallucination (`bad_ratio = 0.05`) can yield `DA = 20`, while 5 minor morphological tags (`bad_ratio = 0.40`) can yield `DA = 80`. Forcing consistency between an unweighted token error density and sentence DA injects label noise!

### Q4. Why is pooled Pearson affected by language-direction distribution shift?
- `train.parquet` and `val.parquet` contain **zero** `X-en` examples; all 2,400 training rows are `en-X` with **mean DA = `76.09`**.
- The challenge slice adds 3 unseen reverse-direction pairs: `et-en` (mean `54.13`), `ne-en` (mean `36.40`), and `si-en` (mean `51.08`).
- Because models trained on `en-X` predict `75–85` on `ne-en`/`si-en`, **between-language offset bias** (`MAE = 39.6–46.0` on `ne-en`) dominates pooled Pearson variance, even when within-language ranking is positive (`0.22–0.32`).

### Q5. Is the dataset itself creating misleading conclusions?
**Yes, in three ways**:
1. **Sparsity of Joint Labels**: Only 40% of `train.parquet` (960/2,400) has both `da_mean` and `wtag`.
2. **Telugu (`en-te`) Noise**: Even COMETKiwi (560M InfoXLM-Large) achieves only **`r = 0.1666`** on `en-te` (`v21`/`v22` get `-0.016` to `0.060`), indicating severe annotation noise in `en-te`.
3. **Pooled vs. Within-Language Confounding**: Pooled Pearson rewards predicting lower mean scores for `ne-en`/`si-en` almost as much as ranking translations accurately within a language.

### Q6. Are existing evaluation protocols sufficient?
**No.** Evaluating only pooled Pearson + threshold-tuned BAD-F1 hides: (a) threshold artifacts (`AUROC = 0.475` with `F1 = 0.567`), (b) cross-lingual offset vs. within-language ranking, and (c) critical semantic errors (hallucinations, negations, entities) vs. benign morphological `BAD` tags.

### Q7. Is our main research problem incorrectly defined?
**Partially Yes.** Treating token-level `OK/BAD` density as a proxy for sentence DA—and trying to build a novel 5-head MiniLM-L12 multitask architecture—is solving the wrong problem. The real unsolved scientific problems in Indic/Multilingual QE are:
1. **Error-Severity-Weighted / Causal Cross-Signal Modeling** (not unweighted token density consistency),
2. **Zero-Shot Cross-Lingual Score Calibration & Subspace Alignment** (fixing the 40-point `ne-en`/`si-en` shift without target labels), and
3. **Distribution-Free Subgroup-Fair Uncertainty** (conformalized QE rather than collapsing heteroscedastic NLL).

### Q8. Which existing conclusions are statistically unreliable?
- Any claim that `V21-D` (`BAD-F1 = 0.5674`) improved token detection is **statistically unreliable** because its `AUROC = 0.4752` (worse than random).
- Any claim that heteroscedastic NLL in `v21_d` or `v22_exp2` provides useful uncertainty is **refuted** (`Unc Spearman = 0.0177` and `-0.0494`).
- Any claim of universal Indic generalization is **unreliable** given `en-te` ($r \approx 0$) and uncalibrated `ne-en`/`si-en` (`MAE = 30–46`).
