# Failure-to-Architecture Analysis: What Our Failures Prove About Architectural Assumptions

## 1. Verified Historical Failures (Independently Audited)
1. **Original Consistency Failure**: Ground-truth correlation between human `da_mean` and binary `bad_ratio` is `r = -0.1331` (`train`, `n=960`), `r = -0.1062` (`val`, `n=662`), and `r = -0.0388` (`en-ta` challenge, `n=1,052`).
   - *Architectural Lesson*: Binary `OK/BAD` token error density is **not** a monotonic proxy for sentence quality degradation. Any architecture that forces scalar agreement between unweighted token error counts and sentence DA encodes a false structural prior.
2. **Complex Multitask Failure (`v21_d` & `v22_exp2`)**:
   - `v21_d`: Pooled Pearson `0.1804`, Token AUROC `0.4752` (worse than random `0.50`; `BAD-F1 = 0.5674` was a `th=0.20` artifact).
   - `v22_exp2`: Pooled Pearson `0.1971`, Token AUROC `0.4807`, Unc Spearman `-0.0494`.
   - *Architectural Lesson*: Compressing 4 competing objectives (unbounded heteroscedastic NLL, token classification, consistency, ranking) into a single 384-d `MiniLM-L12` representation causes destructive gradient interference.
3. **Simplified Baseline (`v22_exp1`)**:
   - 3-seed Pooled Pearson `0.2956 ± 0.0221`, Spearman `0.2900 ± 0.0112`, Cross-Lingual $r = +0.2630 ± 0.0460$.
   - *Architectural Lesson*: Removing harmful objectives beats adding more heads, **yet** our new probing shows `v22_exp1` still relies heavily on a **target-only fluency shortcut** (`Target-Only r = 0.3864 > Original r = 0.2653`!).
4. **C2 Unsupervised Feature Alignment Failure**:
   - `E6_full_c2`: Pooled $r = 0.2393 ± 0.0453$, Seen-$r = 0.2912$, Unseen-$r = 0.2043$ vs. `E0_baseline`: Pooled $r = 0.2956 ± 0.0221$, Seen-$r = 0.3984$, Unseen-$r = 0.0886$.
   - *Architectural Lesson*: Post-hoc linear alignment of target embeddings to source statistics (`z_t -> mu_s, Cov_s`) cannot fix cross-direction shift when target directions (`ne-en` DA=`36.4`) have genuinely different quality distributions than source (`train` DA=`76.1`).
