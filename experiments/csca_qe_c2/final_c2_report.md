# Final Scientific Report: Candidate C2 (Zero-Shot Unsupervised Representation Adaptation)

## 1. Executive Summary
We conducted a zero-training (0 epochs), strictly leakage-free empirical evaluation of **Candidate C2** (*Unsupervised Subspace Mean-Centering & Outlier-Dimension Whitening*) on frozen `v22_exp1_attn_focal` checkpoints (Seeds `42, 43, 44`) using disjoint unlabeled target adaptation pools (`804–813` samples per unseen `X-en` direction, 0 overlap with the `2,500`-example evaluation set).

**Result**: **Candidate C2 is decisively falsified.** `E0_baseline` (no adaptation) outperforms `E1`–`E6`, `CORAL`, `ZCA`, and `PCA` on 3-seed Pooled Pearson (`0.2956 ± 0.0221` vs. `0.2393 ± 0.0453` for `E6_full_c2`), Pooled MAE (`18.75` vs. `19.58`), and Seen-$r$ (`0.3984` vs. `0.2912`), with `E6_full_c2` also failing to beat standard `CORAL` (`0.2435`) or `E2_var_norm` (`0.2490`).

---

## 2. Final Scientific Verdict (Answering All 12 Questions)

1. **Does C2 improve the existing baseline?** **No.** It degrades Pooled Pearson (`0.2956 -> 0.2393`) and Pooled MAE (`18.75 -> 19.58`).
2. **Does it improve unseen `X-en` directions?** **No in substance.** Within-LP Pearson on `et-en` (`0.2777 -> 0.2679`), `ne-en` (`0.1357 -> 0.1297`), and `si-en` (`0.2658 -> 0.2584`) all drop slightly, and `ne-en` MAE worsens (`41.07 -> 41.44`). The pooled `Unseen_r` shift (`0.0886 -> 0.2043`) is a cross-pair offset artifact.
3. **Does it preserve performance on seen directions?** **No.** `Seen_r` drops from `0.3984` to `0.2912`, and `Seen_MAE` worsens from `14.43` to `15.47`.
4. **Which component provides the improvement?** None improves over `E0_baseline`; `E4_outlier_rem` is least harmful (`0.2941`) only because it barely alters the embeddings (`drift = 0.52`).
5. **Does it outperform standard unsupervised normalization?** **No.** `E6_full_c2` (`0.2393`) trails `E2_var_norm` (`0.2490`), `CORAL` (`0.2435`), and `E1_mean_center` (`0.2429`).
6. **Is the gain statistically significant?** **No** — the *degradation* vs. `E0_baseline` is statistically significant ($p = 1.000$ for improvement; $\Delta r = -0.0840$ on Seed 42).
7. **Does the existing regression head remain valid?** Only under source-matched affine transforms (`CORAL`/`E1`); unscaled `PCA_whiten` (`r = -0.0087`) and `ZCA_whiten` (`r = 0.2101`) break the non-linear `Tanh` MLP basis.
8. **Is the approach genuinely zero-shot with respect to target quality labels?** **Yes** (0 target labels accessed; verified in `data_leakage_audit.md`).
9. **Is the approach transductive or inductive?** **Strictly inductive** (disjoint adaptation pool with 0 UID overlap).
10. **What is the closest existing research?** **CORAL** (*Sun et al., AAAI 2016*), **BERT-Whitening** (*Su et al., 2021*), and **Multilingual Subspace Geometry** (*Chang et al., EMNLP 2022; Hämmerl et al., ACL 2023*).
11. **What is the exact defensible novelty, if any?** **Negative methodological finding**: proving that unsupervised feature-distribution matching (`z_t -> mu_s, Cov_s`) is **ill-posed for cross-direction MT QE** because `en-X` $\to$ `X-en` exhibits genuine label/quality shift (`DA 76.1 -> 36.4`), not pure covariate shift.
12. **Is this suitable as a standalone research contribution?** **No** as a positive method paper.

### Selected Final Verdict
> **`No meaningful improvement`**

*(Recommended pivot: abandon unsupervised `z_t -> mu_s` feature alignment, and investigate **C1: Post-Edit-Derived Continuous Token Error Severity** or **C3: Causal Source-Necessity Regularization** from our Discovery ranking.)*
