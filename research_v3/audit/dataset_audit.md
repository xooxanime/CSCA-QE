# Phase C — Dataset Verification Audit

**Official Dataset:** [surrey-nlp/IndicQE-APE](https://huggingface.co/datasets/surrey-nlp/IndicQE-APE)  
**Paper:** Kanojia et al. (WMT 2026), [https://aclanthology.org/2026.wmt-main.19/](https://aclanthology.org/2026.wmt-main.19/)  
**Local Files Audited:** `data/raw/*.parquet` and `data/processed/*.parquet` (no local HF snapshot folder present on this machine to read commit hash).

---

## 1. Why Does the Existing Research Use Only 2,400 Training Examples?

It is **an intentional stratified subsample for CPU-feasible training**, **not** a missing dataset revision or broken download.
- `data/raw/train.parquet` contains the full **87,253** training segments (`72,806` valid DA, `8,761` with `wtag`, `44,927` with `post_edit`, `1,923` with `axis_a4`).
- `src/preprocessing.py:13, 37-55` explicitly sets `train_subsample: int = 2400`, groups by `(language_pair, has_wtag)` (10 strata: 4 languages with `wtag` × 2 + 2 languages without `wtag` × 1), samples up to `240` per stratum (`seed=42`), producing **exactly 2,400 rows** (`2,167` valid DA, `960` with `wtag`, `1,609` with `post_edit`).
- `data/processed/{val,test,challenge}.parquet` retain **100%** of their respective raw splits (0 rows dropped).

---

## 2. Schema Verification (All 48 Columns Present)

All 15 required fields exist in every raw and processed parquet file:
`uid`, `source`, `mt`, `language_pair`, `da_mean`, `wtag`, `mt_tokens`, `post_edit`, `has_da`, `has_wtag`, `axis_a4`, `axis_a4_arm`, `sig_bad_density`, `human_ter`, `mqm_spans`.
- **Important note on `mqm_spans`:** Column exists in all splits, but **0 non-null values** in every split (all empty/null in these parquet files).
- **Important note on `mt_tokens` vs `wtag`:** For annotated rows (`662/662` in `val`, `958/960` in `train_proc`), `len(wtag) == len(mt_tokens)` **including** the trailing `"<EOS>"` token. In contrast, `mt.split()` rarely matches `len(wtag)` (only `2/662` in `val`) because `mt_tokens` is punctuation-tokenized.

---

## 3. Split-Level Summary Statistics

| Split | Rows | Valid DA | Missing DA | `wtag` Rows | `post_edit` Rows | `axis_a4` True | BAD-Token Prevalence | Human BAD-Density vs DA (`r`) | DA Mean ± Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw/train.parquet` | 87,253 | 72,806 | 14,447 | 8,761 | 44,927 | 1,923 | 19.62% | -0.1462 | 77.50 ± 14.10 |
| `processed/train.parquet` | 2,400 | 2,167 | 233 | 960 | 1,609 | 99 | 24.09% | **-0.1331** | 76.09 ± 16.23 |
| `processed/val.parquet` | 3,081 | 3,050 | 31 | 662 | 1,565 | 120 | 25.93% | **-0.1062** | 71.10 ± 18.16 |
| `processed/test.parquet` | 10,032 | 9,730 | 302 | 3,181 | 6,518 | **1,139** | **38.31%** | **-0.2509** | 70.36 ± 18.39 |
| `processed/challenge.parquet` | 13,032 | 12,730 | 302 | 3,181 | 8,860 | 1,320 | 38.31% | -0.2509 | 64.95 ± 22.02 |

> **Major Distribution Shift Found:** BAD-token prevalence jumps from **19.62%** in full train (`24.09%` subsampled train, `25.93%` val) to **38.31%** in the official Indic test set! Per-language jump is extreme for `en-mr` (`10.87% → 38.53%`) and `en-ta` (`17.15% → 36.52%`).

---

## 4. Per-Language Statistics

### `processed/train.parquet` (N = 2,400)
| LP | N | Valid DA | Missing DA | `wtag` | `post_edit` | BAD % | Avg Src Words | Avg MT Words | DA Mean ± Std | Human BAD-DA `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en-gu` | 240 | 240 | 0 | 0 | 0 | — | 19.02 | 16.10 | 84.58 ± 15.99 | — |
| `en-hi` | 480 | 414 | 66 | 240 | 327 | 37.50% | 22.30 | 24.37 | 79.33 ± 6.71 | -0.0986 |
| `en-ml` | 480 | 480 | 0 | 240 | 480 | 21.53% | 16.30 | 11.79 | 75.58 ± 22.80 | -0.3934 |
| `en-mr` | 480 | 471 | 9 | 240 | 393 | 11.57% | 24.29 | 18.28 | 67.60 ± 11.87 | -0.3322 |
| `en-ta` | 480 | 322 | 158 | 240 | 409 | 15.48% | 18.06 | 12.42 | 77.16 ± 16.70 | -0.2391 |
| `en-te` | 240 | 240 | 0 | 0 | 0 | — | 20.46 | 14.41 | 78.28 ± 11.00 | — |

### `processed/val.parquet` (N = 3,081)
| LP | N | Valid DA | Missing DA | `wtag` | `post_edit` | BAD % | Avg Src Words | Avg MT Words | DA Mean ± Std | Human BAD-DA `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en-gu` | 350 | 350 | 0 | 0 | 0 | — | 21.65 | 18.23 | 73.33 ± 17.57 | — |
| `en-hi` | 630 | 630 | 0 | 138 | 291 | 40.46% | 24.17 | 25.41 | 74.16 ± 14.12 | -0.1556 |
| `en-ml` | 429 | 429 | 0 | 115 | 429 | 24.15% | 16.53 | 12.18 | 70.62 ± 23.82 | -0.4622 |
| `en-mr` | 663 | 663 | 0 | 161 | 486 | 15.03% | 23.11 | 17.34 | 62.50 ± 15.60 | -0.3140 |
| `en-ta` | 675 | 644 | 31 | 248 | 359 | 19.37% | 19.70 | 13.40 | 78.43 ± 17.98 | -0.1811 |
| `en-te` | 334 | 334 | 0 | 0 | 0 | — | 20.81 | 14.13 | 66.52 ± 13.71 | — |

### `processed/test.parquet` (N = 10,032; Schema/Stats Only — NOT Used for Tuning)
| LP | N | Valid DA | Missing DA | `wtag` | `post_edit` | `axis_a4` | BAD % | Avg Src Words | Avg MT Words | DA Mean ± Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en-gu` | 1,090 | 1,090 | 0 | 0 | 0 | 0 | — | 20.51 | 17.25 | 74.67 ± 18.27 |
| `en-hi` | 2,084 | 1,881 | 203 | 636 | 1,536 | **381** | 39.74% | 21.47 | 24.34 | 73.19 ± 14.68 |
| `en-ml` | 1,436 | 1,436 | 0 | 724 | 1,436 | **34** | 38.75% | 16.35 | 12.51 | 70.70 ± 25.11 |
| `en-mr` | 2,195 | 2,165 | 30 | 769 | 2,098 | **349** | 38.53% | 23.56 | 17.49 | 61.31 ± 15.46 |
| `en-ta` | 2,107 | 2,038 | 69 | 1,052 | 1,448 | **375** | 36.52% | 19.49 | 12.87 | 76.86 ± 16.65 |
| `en-te` | 1,120 | 1,120 | 0 | 0 | 0 | 0 | — | 19.14 | 13.36 | 66.64 ± 14.04 |

**OOD Reverse Pairs in `challenge.parquet` only (3,000 rows, 0 `wtag`):**
- `et-en`: 1,000 rows, DA = 55.23 ± 27.91, `axis_a4 = 73` (`54` badly/barely, `19` well/error-dense)
- `ne-en`: 1,000 rows, DA = 36.48 ± 16.49, `axis_a4 = 53` (`14` badly/barely, `39` well/error-dense)
- `si-en`: 1,000 rows, DA = 50.57 ± 20.82, `axis_a4 = 55` (`5` badly/barely, `50` well/error-dense)

---

## 5. A4 Signal-Conflict Verification

Matches the expected published counts **EXACTLY**:
- `en-hi`: **381** (`380` "scored badly, barely edited", `1` "scored well, error-dense")
- `en-mr`: **349** (`345` "scored badly, barely edited", `4` "scored well, error-dense")
- `en-ta`: **375** (`370` "scored badly, barely edited", `5` "scored well, error-dense")
- `en-ml`: **34** (`0` "scored badly, barely edited", `34` "scored well, error-dense")
- **Total Indic A4:** **1,139** (`1,095` badly/barely, `44` well/error-dense)

> **Critical Design Note for A4 Benchmark:** The two A4 arms are almost completely confounded with language pair! `en-hi`, `en-mr`, and `en-ta` are ~99% `"scored badly, barely edited"`, while `en-ml` is **100%** `"scored well, error-dense"`. Reporting results excluding Malayalam and separately per arm is mandatory.

---

## 6. Leakage & Duplicate Audit

| Comparison | UID Overlap | Source Overlap | MT Overlap |
|---|---:|---:|---:|
| `train_raw` vs `val` | **0** | **0** | 92 |
| `train_raw` vs `test` | **0** | **0** | 175 |
| `train_raw` vs `challenge` | **0** | **0** | 175 |
| `train_proc` vs `val` | **0** | **0** | 4 |
| `train_proc` vs `test` | **0** | **0** | 4 |
| `val` vs `test` | **0** | **0** | 19 |
| `test` vs `challenge` | 10,032 | 9,624 | 9,972 |

**Internal Duplicates (Same source, multiple MT hypotheses):**
- `train_raw`: 87,253 rows, 83,853 unique sources (`3,400` duplicates)
- `train_proc`: 2,400 rows, 2,400 unique sources (`0` duplicates)
- `val`: 3,081 rows, 2,956 unique sources (**125 duplicates**) → **Source-grouped cross-fitting required!**
- `test`: 10,032 rows, 9,624 unique sources (**408 duplicates**) → **Source-grouped bootstrap required!**
- `challenge`: 13,032 rows, 12,624 unique sources (`408` duplicates)
- Note: `challenge.parquet` strictly **contains** all 10,032 rows of `test.parquet`. Never merge them without deduplication.
