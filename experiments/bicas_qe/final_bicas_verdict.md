# Final Devil Mode 5.0 Verdict — BICAS-QE

## Selected Decision (Section 14)

**2. Promising architectural contribution requiring implementation** *(with mandatory pruning of `u_omit` and mandatory pairing with group-distance `RBF-GP`/`Mahalanobis`!)*.

---

## Mandatory Answers (Section 14)

1. **What is the precise missing capability?**
   Test-time, label-free **source-target evidence sufficiency** coupled to **within-LP conditional reliability**—distinguishing well-grounded from poorly-grounded translations inside unseen directions without target-LP calibration labels.
2. **What existing architectures cannot do it?**
   - `v22_exp2` heteroscedastic head collapses (`X-en Unc_Err_Spearman = -0.0933`, `Excess_AURC = 17.91`) and drops uncertainty when source is deleted (`13.985 -> 11.648`).
   - `Mahalanobis LP-OOD` and `Frozen RBF-GP` fail **within** both `Seen` (`-0.0584`, `-0.0350`) and `Unseen` (`-0.1348`, `-0.1048`), worsening selective `MAE` as coverage tightens.
3. **What does `BICAS-QE` introduce?**
   A revised sufficiency gate driven by **normalized bidirectional cross-attention entropy** ($H_{\text{align}}$) + **latent distance** ($d_{\text{GP}}$)—explicitly **dropping raw `1 - max cos` (`u_omit`)**, which our frozen validation disproved (`-0.2428` overall, `-0.1257` unseen).
4. **Why is it not simply cross-attention plus uncertainty?**
   Ordinary cross-attention pooled into `[CLS]`/`AttnPool` + heteroscedastic MLP (`v22_exp2`) fails (`-0.0933` on `X-en`), whereas isolating directional attention entropy yields monotonic risk-coverage improvements inside both `Seen (14.36 -> 13.00)` and `Unseen (31.81 -> 29.68)`.
5. **Does it outperform SNGP (`Frozen RBF-GP`)?**
   **Yes within groups:** `Frozen_BiAlign_Entropy` beats `Frozen_RBF_GP` on `Seen` (`+0.0752` vs `-0.0350`; `Excess_AURC 7.22` vs `8.49`) and `Unseen` (`+0.0685` vs `-0.1048`; `Excess_AURC 14.20` vs `16.70`). **No when pooled** (`-0.2451` vs `+0.0847`), proving both are needed.
6. **Does it outperform Mahalanobis LP-OOD?**
   **Yes within groups:** Beats `Mahalanobis_OOD` on `Seen` (`+0.0752` vs `-0.0584`), `Unseen` (`+0.0685` vs `-0.1348`), `ne-en` (`+0.1904` vs `-0.0880`), and `si-en` (`+0.1161` vs `-0.1725`).
7. **Does it improve natural unseen-direction reliability?**
   **Promisingly on `ne-en` (`+0.1904`) and `si-en` (`+0.1161`),** and reduces `Unseen` selective `MAE` (`31.81 -> 29.68`), though aggregate `Unseen` CI (`[-0.0110, +0.1464]`) is not yet significant and trails `E5_NativeUnc` (`+0.1509`) until trained.
8. **Does it work within individual language pairs?**
   **Partially:** Works on `ne-en (+0.1904)`, `si-en (+0.1161)`, `et-en (+0.0373; FertNorm +0.2522)`, `en-hi (+0.0456)`, `en-te (+0.0104, best of all models)`; **fails** on Dravidian `en-ml (-0.2425)` and `en-ta (-0.1888)`.
9. **Does it survive morphological normalization?**
   Raw `u_omit` fails even after linear `FertNorm` (`-0.2316` overall, `-0.1148` unseen). `BiAlign_Entropy` is far more robust within `X-en` and `en-hi/te`, but Dravidian fertility (`2.42–2.55`) still requires learned normalization.
10. **Is its novelty defensible?**
    **Conditionally yes—only after training.** If a trained `BICAS-QE` (`Entropy + GP-distance`, without `u_omit`) beats `E5_NativeUnc`, `SNGP`, and `Mahalanobis` on natural `X-en` `Excess_AURC` and fixes `en-ml/ta`, it is defensible as a specialized conditional reliability architecture for multilingual QE.
11. **Should implementation begin?**
    **Yes—a single 2-epoch controlled implementation on `MiniLM-L12`** using the **pruned** design (`BiAlign_Entropy` + `RBF-GP` distance, **dropping `u_omit`**), evaluated strictly on natural `Full2443` against `E5_NativeUnc` and `SNGP`. If it fails to beat `E5` and `SNGP` on natural `Unseen Excess_AURC`, reject `BICAS-QE`.
