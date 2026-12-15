# Confound Analysis & Critical Failure Checks (Sections 4, 6, & 7)

## 1. Dataset Controls & Missingness (Section 4)

- **Source Pool:** `results/predictions/e1_regression_preds.csv` ($N = 2,500$ reference UIDs) matched against `data/processed/challenge.parquet`.
- **Missing Examples:** `57` examples have `NaN` in `da_mean`, leaving **`Full2443` ($N = 2,443$)** as the largest valid common evaluation subset, and **`Probe300` ($N = 300$, `random_state=42`)** for direct replication.
- **Language-Pair Composition & DA Distribution (`Full2443`):**
  - **Seen (`en-X`, $N = 1,867$):** `en-gu` (210, DA 72.74±18.34), `en-hi` (353, 72.64±13.89), `en-ml` (274, 72.49±25.01), `en-mr` (425, 60.17±15.32), `en-ta` (409, 77.01±16.62), `en-te` (196, 66.38±13.61). **Seen DA mean = `70.09 ± 18.33`.**
  - **Unseen (`X-en`, $N = 576$):** `et-en` (196, 54.13±27.47), `ne-en` (193, 36.40±17.56), `si-en` (187, 51.08±19.85). **Unseen DA mean = `47.20 ± 23.39`.**
  - **Overall DA (`Full2443`):** mean `64.69 ± 21.91`, median `67.75`, IQR `(49.79, 80.00)`. (`Probe300`: overall `63.00 ± 22.72`; Seen `69.21 ± 18.06`; Unseen `44.04 ± 25.00`).
- **Token Lengths & Truncation:**
  - Both MiniLM-L12 and XLM-R-Base (SentencePiece) average `29.3` source tokens (max `172`) and `31.2` MT tokens (max `187`), total `63.4` tokens.
  - Truncation rate at `max_length=128` is **`4.79%` (`117/2,443`)**; at `max_length=512` (COMETKiwi) it is **`0.00%` (`0/2,443`)**.

---

## 2. Language Identity & Variance Decomposition (Section 6)

From `variance_decomposition.csv` on `MiniLM_v22_s42` (`Full2443`, frozen encoder representations $Z$):
- **9-Class LP Linear Probe Accuracy (5-fold stratified CV):** **`0.5968 ± 0.0174`** (permutation null mean `0.1372`, $p < 0.05$); **Macro-F1 = `0.5801`**.
- **Variance Decomposition (Ridge $\alpha = 1.0$, same $R^2$ definition):**
  - Total $Z$ variance explained by LP ID: **`R^2 = 0.0787`**.
  - Total $Z$ variance explained by human DA: **`R^2 = 0.0243`**.
  - **Partial $R^2$ of $Z$ by LP | DA:** **`0.0708`** vs. **Partial $R^2$ of $Z$ by DA | LP:** **`0.0160`**.
- **Residual Error Predictability:**
  - Predicting `|Error|` from `DA` alone gives `R^2 = 0.4807`; adding `LP` increases `R^2` to **`0.5904`** (`+0.1097`), confirming that language-pair identity strongly predicts systematic calibration error.

---

## 3. All 10 Critical Failure Checks (Section 7)

| # | Check | Empirical Finding | Verdict |
|---|---|---|---|
| **1** | **Is the target-only advantage caused by source removal changing token positions?** | **Partially, but mostly by removing source-language/LP mean bias.** `Source_Length_Ctrl` (padding source with `"."` to preserve MT token positions) *also* yields higher pooled $r$ than `Original` in `MiniLM_v22_s42` (`0.4123` vs `0.2708`), `MiniLM_v22_s44` (`0.4519` vs `0.3132`), and `E6` (`0.5391` vs `0.3327`), while `MiniLM_v22_s43` drops (`0.1486` vs `0.3029`). Thus position shift alone is not the sole cause; removing semantic source content itself shifts `en-X` vs `X-en` group means. | **Secondary / Mixed** |
| **2** | **Is it caused by sequence truncation?** | **No.** Truncation `@128` affects only `4.79%` (`117/2,443`) of examples. On the **non-truncated** subset (`N=2,326`), `MiniLM_v22_s42` still shows `Target_Only r = 0.3756 > Original r = 0.2843`. (On the 117 truncated examples, `Original` degrades to `-0.0523` vs `Target_Only 0.2067`). | **Refuted as primary cause** |
| **3** | **Does the model exploit language identity?** | **Yes.** 9-class LP probe achieves `59.68%` CV accuracy (null `13.72%`), partial $R^2(\text{LP} \mid \text{DA}) = 0.0708$ (>4× larger than `DA | LP = 0.0160`), and LP adds `+0.1097` $R^2$ to predicting residual error. | **Confirmed** |
| **4** | **Does source information improve semantic adequacy but harm calibration?** | **Opposite for MAE, nuance for pooled vs within-LP!** Removing the source **worsens MAE** in MiniLM (`18.48 -> 21.06` in s42, `19.19 -> 21.08` in s43, `18.57 -> 22.75` in s44) and COMETKiwi (`15.40 -> 30.76`), and **destroys within-LP adequacy** (`Seen_r` and Macro Avg $r$ drop sharply). The pooled $r$ increase in MiniLM/E6 happens because `Original` over-predicts unseen `X-en` (`ne-en` mean pred `75.00` vs true DA `36.40`), whereas `Target_Only` coincidentally widens the `en-X` vs `X-en` prediction gap (`~85` vs `~72.7`), aligning with the `22.89`-point true DA gap! | **Nuanced / Confound Revealed** |
| **5** | **Does the effect persist within individual language pairs?** | **NO! It completely reverses within individual language pairs.** In `MiniLM_v22_s42` (`Full2443`), within-LP Macro Avg $r$ drops from **`0.2240` (`Original`) to `0.1028` (`Target_Only`)**—dropping in **8 of 9 language pairs** (`en-gu: 0.3532->0.0901`, `en-hi: 0.2088->0.1167`, `en-ml: 0.2647->0.1994`, `en-mr: 0.3188->0.2624`, `en-ta: 0.3962->0.0307`, `et-en: 0.2154->0.1508`, `ne-en: 0.0923->-0.0762`, `si-en: 0.1824->0.1082`; only `en-te` is near-zero noise `-0.0160->0.0431`). In `E6_XLMR_Base` (`Full2443`), within-LP Macro Avg $r$ drops from **`0.3728` to `0.2141`**—dropping in **all 9 of 9 language pairs**! | **REFUTED (Simpson's Paradox)** |
| **6** | **Does the effect survive source masking and length controls?** | On **pooled $r$**, yes for MiniLM s42/s44 and E6 (`Source_Masked` and `Source_Length_Ctrl` beat `Original` pooled $r$), but **no** for MiniLM s43 (`0.3029 -> 0.1830 / 0.1486`) and **no** for COMETKiwi (`0.6785 -> 0.2167 / 0.3703`). On **within-LP Macro $r$**, `Original` beats every control in all models. | **Only in pooled $r$ for 2/3 MiniLM seeds & E6** |
| **7** | **Does it appear in all three architectures?** | **NO.** It appears in pooled $r$ for `MiniLM-L12` (2 of 3 seeds) and `E6 XLM-R-Base`, but **completely disappears in `COMETKiwi` (`InfoXLM-Large`)**, where `Original` (`r = 0.6785`) crushes `Target_Only` (`0.3549`), `Source_Masked` (`0.2167`), and `Shuffled_Source` (`0.1887`) on pooled, within-LP, seen, unseen, and MAE. | **Refuted across architectures** |
| **8** | **Does it occur only in reverse directions?** | **No, it is a cross-direction pooling artifact.** Within `en-X`, `Target_Only` *hurts* `Seen_r` in every model (`MiniLM s42: 0.3538->0.1491`, `E6: 0.4780->0.3485`, `COMETKiwi: 0.5953->0.2505`). Within `X-en` (`et-en`, `ne-en`, `si-en`), `Target_Only` *also* hurts within-LP $r$ in `MiniLM s42` and `E6`. Only when `en-X` and `X-en` are **pooled together** does `Target_Only` score higher $r$, because it shifts `en-X` predictions up and `X-en` predictions down. | **Cross-direction pooling artifact** |
| **9** | **Does it depend on particular DA score ranges?** | **Yes.** On `MiniLM_v22_s42` (`Full2443`), in `Low DA (<50)` ($N=612$, mostly `X-en`), `Original` has `r = -0.0096` vs `Target_Only r = 0.3752` (though `Original` MAE `37.43` < `Target_Only` `41.91`). In `Mid DA (50-80)` ($N=1,212$) and `High DA (>=80)` ($N=619$), `Original` beats `Target_Only` (`0.1044 > 0.0730` and `0.1875 > 0.1828`). | **Concentrated in Low DA (<50)** |
| **10** | **Is the result driven by a few extreme examples?** | **No.** Trimming the top 5% largest prediction shifts (`N=2,320`) preserves the pooled gap (`Original r = 0.2849` vs `Target_Only r = 0.3919`). It is a systematic group-level mean shift. | **Systematic, not outliers** |
