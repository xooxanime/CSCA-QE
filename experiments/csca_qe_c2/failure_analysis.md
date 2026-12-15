# Failure Analysis: Answering All 10 Devil Mode Investigations

1. **Does mean-centering remove useful language-specific information?**
   - **Yes.** Shifting `en-mr` (`DA=60.2`) and `et-en`/`si-en` to match `train.parquet` (`DA=76.1`) erases genuine cross-pair quality differences, dropping `Seen_r` from `0.3984` to `0.2969` and increasing `en-mr` MAE from `12.91` to `19.01`.
2. **Does whitening amplify noisy embedding dimensions?**
   - **Yes.** Unscaled `PCA_whiten` (`r = -0.0087`) and `ZCA_whiten` (`r = 0.2101`) amplify low-variance dimensions and rotate the feature basis expected by the `Linear(384,192)` head. Even regularized `E3_reg_whiten` drops Pooled $r$ to `0.2298`.
3. **Does outlier-dimension removal discard meaningful semantic information?**
   - Replacing top-10 shifted dims (`E4_outlier_rem`) slightly hurts (`0.2956 -> 0.2941`, `p = 0.999` vs `E0`), showing those dimensions carry mild signal rather than pure noise.
4. **Does target adaptation improve one language direction while damaging another?**
   - **Yes.** `E1_mean_center` slightly lowers `si-en` MAE (`32.59 -> 29.00`) and `en-gu` MAE (`17.22 -> 15.19`) while **worsening** `en-mr` MAE (`12.91 -> 19.01`) and `et-en` MAE (`24.61 -> 29.12`).
5. **Does C2 improve correlation but worsen MAE?**
   - **It worsens BOTH** overall (`Pooled_r: 0.2956 -> 0.2393`, `Pooled_MAE: 18.75 -> 19.58`). The apparent jump in `Unseen_r` (`0.0886 -> 0.2043`) is purely an inter-pair offset shift between `et-en` and `si-en`, while **within-LP Pearson on `ne-en` (`0.1357 -> 0.1297`), `si-en` (`0.2658 -> 0.2584`), and `et-en` (`0.2777 -> 0.2679`) all slightly drop!**
6. **Does the trained regression head remain calibrated after transformation?**
   - Only when transformed back to $(\boldsymbol{\mu}_s, \boldsymbol{\Sigma}_s)$; unscaled `PCA`/`ZCA`/`E1b_zero_center` shift outputs toward `50.0` (`Seen_MAE` jumps from `14.43` to `21.65–22.26`).
7. **Is the apparent `Unseen_r` gain caused by cross-pair offset rather than within-LP ranking?**
   - **Yes!** Within each unseen pair (`et-en`, `ne-en`, `si-en`), correlation does **not** improve at all.
8. **Does the transformation work across multiple seeds?**
   - Consistently **fails** across all 3 seeds (`42, 43, 44`): `E0_baseline` wins on every seed's Pooled $r$ and MAE.
9. **Does C2 outperform ordinary CORAL and standard normalization?**
   - **No.** `E6_full_c2` (`0.2393`) is worse than `CORAL` (`0.2435`), `E1_mean_center` (`0.2429`), `E2_var_norm` (`0.2490`), and `E0_baseline` (`0.2956`).
10. **Why is C2 fundamentally flawed for QE?**
    - Unsupervised feature alignment assumes the target domain has the **same conditional quality distribution** as the source domain (`train DA = 76.1`). When `ne-en` translations are genuinely worse (`DA = 36.4`), forcing `ne-en` embeddings to look like `train` embeddings guarantees the head still predicts `~76` (`ne-en MAE = 41.44`).
