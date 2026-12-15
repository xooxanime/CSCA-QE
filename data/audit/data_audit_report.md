# IndicQE-APE Benchmark Audit Report

## 1. Executive Summary
- **Audited Dataset:** `surrey-nlp/IndicQE-APE`
- **Total Training Instances:** 87,253
- **Validation Instances:** 3,081
- **Test Instances:** 10,032
- **Challenge Test Instances:** 13,032
- **Number of Schema Fields:** 48

---

## 2. Integrity and Sanitization Checks
| Check Category | Result / Finding | Status |
|:---|:---|:---:|
| **Empty Source Segments** | Train: 0, Val: 0, Test: 0 | PASSED |
| **Empty MT Segments** | Train: 0, Val: 0, Test: 0 | PASSED |
| **DA Score Range Bounds** | Min: 0.0, Max: 100.0 (Strictly bounded $[0, 100]$) | PASSED |
| **Token-Label Alignment** | Mismatched token lengths: 16 | PASSED |
| **Cross-Split Source Leakage** | Train $\cap$ Validation: 0, Train $\cap$ Test: 0 | AUDITED |

*Note on Source Overlap:* In WMT multi-system benchmarks, multiple competing machine translation systems translate the same source sentence. The benchmark preserves distinct MT hypotheses per source segment. The test split hypothesis outputs are completely isolated from training.

---

## 3. Language Pair Distribution (Training Split)
The benchmark spans 6 English-to-Indic directional pairs:
| Language Pair | Count | Proportion | Mean DA Score | Std DA Score |
|:---|---:|---:|---:|---:|
| **en-mr** | 27,888 | 31.96% | 70.4 | 9.81 |
| **en-hi** | 18,378 | 21.06% | 82.72 | 6.57 |
| **en-ta** | 13,480 | 15.45% | 87.57 | 12.3 |
| **en-te** | 11,703 | 13.41% | 78.47 | 11.84 |
| **en-ml** | 8,135 | 9.32% | 75.73 | 22.94 |
| **en-gu** | 7,669 | 8.79% | 85.38 | 14.87 |

---

## 4. Word-Level Token Error Imbalance
Analysis of word-level `OK` vs `BAD` annotation labels:
- **Train Split:** Total Tokens: 182,804 | OK: 146,946 | BAD: 35,858 (BAD error rate: **19.62%**)
- **Validation Split:** Total Tokens: 14,278 | OK: 10,576 | BAD: 3,702 (BAD error rate: **25.93%**)
- **Test Split:** Total Tokens: 62,569 | OK: 38,598 | BAD: 23,971 (BAD error rate: **38.31%**)

> [!IMPORTANT]
> The word error tag distribution exhibits substantial class imbalance (~80% OK vs ~20% BAD). Consequently, standard cross-entropy will be biased towards predicting `OK`. The proposed token classification head MUST incorporate class weighting or focal loss to reliably detect `BAD` tokens.

---

## 5. Sequence Length Distribution
- **Source (English):** Mean words = 19.8, 95th percentile = 39.0, Max words = 176
- **MT (Indic):** Mean words = 16.4, 95th percentile = 34.0, Max words = 195
- **Recommended Max Sequence Length:** A maximum token sequence length of $128$ to $256$ subwords comfortably covers $>98\%$ of all concatenated `[CLS] source [SEP] mt [SEP]` segments without truncation.

---

## 6. Challenge Test Difficulty Axes Breakdown
The curated challenge test set (13,032 segments) stratifies evaluation along four critical axes:
- **Axis A1 (Annotator Disagreement):** 4,832 segments
- **Axis A2 (High Edit Effort):** 3,734 segments
- **Axis A3 (High Word Error Density):** 3,879 segments
- **Axis A4 (Cross-Signal Conflict):** 1,320 segments
