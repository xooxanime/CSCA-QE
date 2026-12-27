# Phase 3: `2×2` Crossed-Pair Bilingual Matching Analysis

**Files:** [matching_accuracy.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/matching_accuracy.csv), [interaction_margins.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/interaction_margins.csv), [language_wise_results.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/language_wise_results.csv).  
**Metric:** `D = Q11 + Q22 - Q12 - Q21`; `Matching Accuracy = mean(1[D > 0] + 0.5 * 1[D == 0])`; `Strict 4-Way = P(Q11>Q12 & Q11>Q21 & Q22>Q12 & Q22>Q21)`.

| Mode (`n_groups`) | MiniLM s42 | MiniLM s43 | MiniLM s44 | XLM-R E7 | `C4` Len-Only | `C5` Len+LP | `Additive` Ctrl |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random` (`240`) | 0.442 | 0.642 | 0.688 | **0.725** | 0.835 | 0.863 | **0.500** (`D=0.000`) |
| `src_len_ctrl` (`240`) | 0.396 | 0.604 | 0.488 | **0.613** | 0.613 | 0.602 | **0.500** |
| `mt_len_ctrl` (`240`) | 0.367 | 0.563 | 0.425 | **0.596** | 0.546 | 0.544 | **0.500** |
| `joint_len_ctrl` (`240`) | 0.458 | 0.617 | 0.429 | **0.621** (`4way=0.033`) | 0.550 | 0.558 | **0.500** |
| `domain_joint_len_ctrl` (`230`) | **0.404** (`p=.003`) | 0.609 | **0.526** (`p=.466`) | **0.539** (`p=.255`, `4way=0.030`) | 0.565 | 0.644 | **0.500** (`D=0.000`) |

**Key Conclusions:**
1. **Mathematical & Experimental Verification:** `Additive_len_control` produces `mean_D = -0.0000`, `std_D = 0.0000`, `match_acc = 0.5000` across all 5 modes.
2. **Non-Additive Length Ratios Explain `random` Interaction:** `C4_len_only_gbr` (with **no transformer**) achieves `0.835` matching accuracy and `mean_D = +21.97` on `random` `2×2` groups purely via non-additive length-ratio features (`src_len / mt_len`).
3. **Collapse Under Strict Controls:** Under `domain_joint_len_ctrl`, `XLM-R E7` drops to **`0.5391`** (`95% CI [0.474, 0.604]`, `p = 0.255` vs chance), with `strict_4way_acc = 0.0304` and `mean_D = +0.262`. The 3 MiniLM seeds average `0.513` (`0.404, 0.609, 0.526`).
4. **Tie-tolerance sensitivity:** Across `tol ∈ {0, 1e-4, 0.05, 0.25}`, neural matching accuracies vary by `< 0.015`.
