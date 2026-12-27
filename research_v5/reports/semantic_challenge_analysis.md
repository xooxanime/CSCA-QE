# Phase 3: Exploratory Semantic Challenge Set Analysis

**Files:** [semantic_challenge_candidates.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/challenge/semantic_challenge_candidates.csv), [human_review_template.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/challenge/human_review_template.csv), [semantic_challenge_summary.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/semantic_challenge_summary.csv).  
*(All 815 candidates are explicitly marked `UNVERIFIED_SYNTHETIC` and are not human annotations.)*

| Category | Transformation | N | Len Diff | MiniLM Mean Diff | MiniLM % Orig > Mod | XLM-R E7 Mean Diff | XLM-R E7 % Orig > Mod |
|---|---|---:|---:|---:|---:|---:|---:|
| `meaning_changing` | `entity_substitution` | 23 | 0.00 | -0.078 | 47.8% | -0.145 | 34.8% |
| `meaning_changing` | `incorrect_number` | 90 | 0.00 | +0.046 | 55.6% | +0.040 | **62.2%** |
| `meaning_changing` | `negation_reversal` | 117 | +0.92 | -0.241 | 28.2% | -0.096 | 45.3% |
| `meaning_changing` | `semantic_mismatch_len_matched` | 117 | +0.04 | -0.357 | 48.7% | -0.229 | 48.7% |
| `meaning_changing` | `word_omission` | 117 | -1.00 | +0.087 | 54.7% | +0.168 | 62.4% |
| `meaning_changing` | `word_repetition` | 117 | +1.00 | +0.011 | 53.0% | -0.079 | 41.9% |
| `meaning_preserving` | `benign_formatting` | 117 | 0.00 | 0.000 | 2.6% | 0.000 | 0.9% |
| `meaning_preserving` | `punctuation_variation` | 117 | -0.01 | **+0.233** | **78.6%** | **+0.484** | **76.1%** |

**Finding:** Benign punctuation variation shifts scores by `+0.233` (MiniLM) and `+0.484` (XLM-R E7) (`76–79%` directional flip), **exceeding** the magnitude of shifts for incorrect numbers (`+0.04`), entity substitutions (`-0.08 to -0.15`), negation (`-0.10 to -0.24`), and length-matched semantic mismatches (`48.7%`).
