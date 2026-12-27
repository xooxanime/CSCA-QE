# Phase 3: Expanded Shortcut Probes (`N1–N10`)

**Files:** [negative_control_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/negative_control_results.csv), [n1_n10_sample_inspection.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/challenge/n1_n10_sample_inspection.csv).  
**Protocol:** 5 repeats × `108` stratified validation pairs (`18/LP × 6 LPs` = `540` evaluations per negative type), excluding identical sources and identical MTs.

## Summary of 5-Repeat Mean Pairwise Accuracy `P(Q_orig > Q_neg)`

| Negative Type | MiniLM s42 | MiniLM s43 | MiniLM s44 | XLM-R E7 | `C4` Len-Only | `C11` (`Qs+len+LP`) | `Additive` Ctrl |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N1_random_within_LP` | 0.480 | 0.520 | 0.483 | 0.511 | **0.721** | 0.707 | 0.497 |
| `N2_word_len_matched` | 0.456 | 0.552 | 0.512 | 0.521 | 0.562 | 0.581 | 0.499 |
| `N3_subword_len_matched` | 0.450 | 0.515 | 0.500 | 0.519 | 0.529 | 0.500 | 0.494 |
| `N4_char_len_matched` | 0.464 | 0.541 | 0.513 | 0.543 | 0.522 | 0.561 | 0.496 |
| `N5_multi_len_matched` | 0.459 | 0.511 | 0.505 | 0.521 | 0.538 | 0.526 | 0.493 |
| `N6_src_len_matched` | 0.492 | 0.550 | 0.542 | 0.582 | 0.549 | 0.549 | 0.495 |
| `N7_same_domain_len_matched` | 0.457 | 0.536 | 0.495 | 0.540 | 0.546 | 0.537 | 0.499 |
| `N8_high_lexical_overlap` | 0.486 | 0.497 | 0.500 | 0.540 | 0.659 | 0.629 | 0.498 |
| `N9_numeral_corruption` | 0.478 | 0.522 | 0.544 | 0.626 | 0.485 | 0.528 | 0.500 |
| `N10_negation_entity_corrupt` | 0.404 | 0.419 | 0.478 | 0.439 | 0.472 | 0.329 | 0.027 |

**Key Findings:**
1. **Across `N1–N8`, all 3 MiniLM seeds sit around `0.45–0.55` (chance)**, and even **XLM-R E7** is only `0.51–0.58`!
2. On the **high-quality subset (`da_mean >= 75`)**, `XLM-R E7` reaches `0.588` (`N1`), `0.568` (`N2`), `0.541` (`N3`) — slightly above 0.50, still weak.
3. On **`N9_numeral_corruption`**, `XLM-R E7` shows genuine sensitivity (`0.626`), whereas MiniLM remains at chance (`0.478–0.544`).
4. Notice why `C4` gets `0.721` on `N1`: random replacement changes target length, which `C4` exploits; once length is matched (`N3`, `N5`), `C4` drops to `0.529–0.538`.
5. `Additive_len_control` stays at `0.493–0.500` on `N1–N9` (`N10` inserts a word, increasing `mt_len` slightly, which is why additive length models score longer strings slightly higher).
