# Phase 2: Token Head Stability Analysis (MiniLM Seeds 42, 43, 44)

**Data:** Full `val.parquet` (`3,081` rows; `3,050` valid DA; `662` `wtag`-annotated rows = `12,697` valid target words; word-level alignment verified 100% identical across all 3 seeds).

---

## 1. Per-Seed & Ensemble Metrics ([seed_stability.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/seed_stability.csv))

| Seed | Word AUROC | Word AUPRC | Mean ± Std P(BAD) | Entropy | Brier | ECE (10-bin) | BAD-F1 @0.50 | Best BAD-F1 (@th) | Sent r | Seg `mean_bad` vs DA `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | 0.6026 | 0.3741 | 0.4497 ± 0.0385 | 0.6851 | 0.2246 | 0.1803 | 0.2734 | 0.4349 (0.420) | 0.3519 | **-0.0783** |
| `43` | 0.6078 | 0.3690 | 0.4543 ± 0.0222 | 0.6880 | 0.2281 | 0.1855 | 0.0470 | 0.4399 (0.435) | 0.3838 | **+0.2850** |
| `44` | 0.5240 | 0.2903 | 0.4477 ± 0.0181 | 0.6870 | 0.2281 | 0.1783 | 0.0127 | 0.4316 (0.425) | 0.4295 | **-0.3923** |
| `ensemble_mean` | **0.6176** | **0.3924** | 0.4506 ± 0.0193 | 0.6875 | 0.2265 | 0.1851 | 0.0758 | 0.4400 (0.435) | 0.4258 | -0.1190 |

---

## 2. Pairwise Agreement & Per-Language Polarity Flip ([seed_pairwise_agreement.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/seed_pairwise_agreement.csv), [seed_per_language_stability.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/seed_per_language_stability.csv))

- **Sentence predictions are moderately stable** (`r = 0.694–0.840`), **whereas word-level token predictions are anti-correlated between seeds 43 and 44**:
  - `s42 vs s43`: word `r = +0.3831`, `kappa@median = +0.1576`, `sent_r = 0.6942`
  - `s42 vs s44`: word `r = +0.3690`, `kappa@median = +0.2877`, `sent_r = 0.7191`
  - **`s43 vs s44`**: word `r = -0.1413`, word `ρ = -0.2201`, segment `mean_bad` `r = -0.4360`, `kappa@median = -0.2236` (while `sent_r = +0.8400`!).
- **Per-language polarity flip:** On `en-ta`, `r(mean_BAD_prob, DA)` is `+0.0164` (`s42`), **`+0.3301`** (`s43`), and **`-0.4698`** (`s44`). On `en-ml`, `+0.2175` (`s42`), `+0.3252` (`s43`), `-0.3767` (`s44`).

---

## 3. Root Causes (Distinguishing Observed Evidence vs Hypotheses)

- **Observed:** Token probabilities sit in a near-uniform max-entropy band (`0.45 ± 0.02–0.04`, entropy `0.687` vs max `0.693`, `ECE ≈ 0.18` vs true `26.96%` BAD prevalence). Focal loss (`α=0.65, γ=2.0`) compresses logits around `0.45`, and with only **960** annotated training rows (0 in `en-gu`/`en-te`) and **2 epochs** on a 118M encoder, the token head has minimal discriminative signal (`AUROC 0.52–0.61`).
- **Observed:** Because `s42, s43, s44` use identical architecture, identical tokenization, and identical `train.parquet`—differing **only** in random seed (which changes `WeightedRandomSampler` batch order, `val_sample` 1,000-row selection, and head initialization)—the polarity flip is **experimentally attributable to random seed variance under severe token-head under-training**.
- **Ruled out:** Tokenization alignment mismatch (verified 100% identical across seeds) and label processing bugs (verified `OK=0, BAD=1` in `test_7`).
