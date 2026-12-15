# Dataset and Experimental Protocol Audit (Part 5)

All counts below are `[VERIFIED FROM EXPERIMENT OUTPUT]` directly from `data/processed/{train,val,test,challenge}.parquet` and `results/predictions/e1_regression_preds.csv`.

## 1. Benchmark Provenance
- **Benchmark:** **IndicQE-APE** (Kanojia et al., 2026, *IndicQE-APE: A Consolidated Benchmark for Quality Estimation and Automatic Post-Editing for Indic Languages*, arXiv/WMT ecosystem) combined with WMT-style reverse-direction challenge pairs (`et-en`, `ne-en`, `si-en` from MLQE-PE / WMT QE). `[LITERATURE VERIFIED]`

## 2. Dataset Split Statistics (IEEE Table-Ready)

| Split | Total Rows | Valid DA (`da_mean`) | Missing DA (`NaN`) | DA Mean ± Std | Word-Tag (`has_wtag`) | Post-Edit (`has_pe`) | MQM (`has_mqm`) | Language Pairs |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `train.parquet` | 2,400 | 2,167 | 233 | 76.09 ± 16.23 | 960 (40.0%) | 1,609 | 0 | 6 `en-X` (`ta/ml/mr/hi`: 480 ea; `gu/te`: 240 ea) |
| `val.parquet` | 3,081 | 3,050 | 31 | 71.10 ± 18.16 | 662 (21.5%) | 1,565 | 0 | 6 `en-X` (`ta`: 675, `mr`: 663, `hi`: 630, `ml`: 429, `gu`: 350, `te`: 334) |
| `test.parquet` | 10,032 | 9,730 | 302 | 70.36 ± 18.39 | 3,181 (31.7%) | 6,518 | 0 | 6 `en-X` (`mr`: 2,195, `ta`: 2,107, `hi`: 2,084, `ml`: 1,436, `te`: 1,120, `gu`: 1,090) |
| `challenge.parquet` | 13,032 | 12,730 | 302 | 64.95 ± 22.02 | 3,181 (24.4%) | 8,860 | 0 | 6 `en-X` + 3 unseen `X-en` (`ne-en`: 1,000, `si-en`: 1,000, `et-en`: 1,000) |
| **Matched Eval Slice** (`Full2443` from `2,500` ref UIDs) | 2,500 | **2,443** | 57 | 64.69 ± 21.91 | Subset of `challenge` | — | 0 | 1,867 `en-X` (DA 70.09±18.33) + 576 `X-en` (DA 47.20±23.39) |

## 3. Critical Protocol & Distribution-Shift Findings
1. **Unseen Direction Distribution Shift:** Training and validation contain **only `en-X`** (6 English-to-Indic directions, DA mean `76.09` / `71.10`), whereas the matched challenge evaluation (`2,500` UIDs, `2,443` valid DA) includes **unseen `X-en` directions** (`et-en` 54.13, `si-en` 51.08, `ne-en` **36.40**).
2. **Matched Evaluation Discipline:** All `v1`, `v2`, `v2.1`, `v2.2`, and `COMETKiwi` comparisons in this paper use the **exact same 2,500-UID slice** (`2,443` valid DA examples) from `challenge.parquet`, ensuring zero split mismatch.
3. **Validation-Only Calibration (`v2.2`):** Affine DA calibration ($\hat{y}_{\text{cal}} = a\hat{y} + b$), token temperature scaling ($T$), and token classification threshold $\tau^*$ (`0.25` in `v2.2`; `0.32–0.48` in `v2/v2.1`) were fitted strictly on `val.parquet` (`1,000` sample), never on `challenge.parquet`. `[VERIFIED FROM SOURCE CODE]`
4. **Word-Tag Sparsity:** Only `40.0%` (`960/2,400`) of training examples carry `wtag` OK/BAD annotations; remaining examples have `token_labels = -100` (masked out in token and consistency losses). `[VERIFIED FROM EXPERIMENT OUTPUT]`
