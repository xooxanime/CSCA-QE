# Final Recommendation: BA-CSQE Phase 1 Audit

## Recommendation: **NO-GO** (for the current BA-CSQE architecture on MiniLM-L12)
*(Conditional path to **MODIFY** only if token-level quality is first lifted via a stronger backbone or human-aligned word-tag supervision.)*

---

## Direct Answers to the 12 Decision Questions

1. **Is the existing implementation correct?**  
   **No.** `adaptive_consistency_v21.py` treats ~60% unannotated rows as `bad_density = 0` and has zero gradient in its concordance term under `stop_token_grad=True`; `model_v22.py` (`Exp2`) suffers heteroscedastic NLL variance collapse (`log_var → -5.0`, `Unc Spearman = -0.0494`); `evaluate_v22.py` hits the `0.25` threshold lower bound; `src/model.py`/`evaluate.py` evaluate an untrained token head in `E1`.
2. **Can the reported baseline be reproduced?**  
   **Yes.** All 4 saved `csca_qe_v22` checkpoints reproduced to **0.00000** `pearson_r` difference on their `val_sample (n=1,000)` splits, and saved challenge CSV metrics matched JSONs exactly.
3. **What are the most serious implementation issues?**  
   (a) Unmasked consistency loss on unannotated rows, (b) dead concordance gradients + unregularized gate collapse, (c) heteroscedastic NLL variance collapse on `[0,1]` targets, (d) degenerate `th=0.25` token calibration masking `AUROC=0.4807`, (e) subword label duplication, and (f) pooled evaluation mixing seen `en-X` and unseen `X-en` directions.
4. **Do token features provide additional predictive information?**  
   **Negligibly on MiniLM-L12.** `mean_bad_prob` (s42) has `partial_r(DA | Qs, LP) = -0.0322` (`p = 0.0756`), and its polarity flips across seeds (`-0.078` / `+0.285` / `-0.392`). In RF/GBR, adding all 22 token features to `Qs + length + LP` yields **no** improvement (`+0.027` / `+0.048` MAE, `p > 0.31`).
5. **Does token-based correction improve held-out MAE?**  
   Only marginally over raw `Qs` (`13.65` vs `13.76`, `p = 0.183` not significant), and it is **much worse** than simple non-token recalibration `Qs + length + LP` (`12.77` Ridge / `11.96` GBR).
6. **What is the actual oracle improvement?**  
   `2.0505` MAE (`13.6527 → 11.6022`), **but** a token-free affine control yields `2.0262` MAE (`13.7456 → 11.7195`), showing the oracle gap is mostly noise variance rather than token-specific localization.
7. **Is the correction benefit predictable?**  
   **Yes, in correlation (`r = +0.275` Ridge, `+0.337` GBR, `+0.367` MLP),** *but* this predictability comes from `Qs`, `length`, and `language_pair`—not token features.
8. **Does expected benefit selection beat conventional fusion and sentence-only recalibration?**  
   It beats `E2` sentence-only affine recalibration (`13.11` vs `13.75`), `E3` fixed fusion (`13.56`), `E4` always-correct (`13.65`), and `E5` sigmoid fusion (`13.38`). **However, it loses decisively to `E2b` (`Qs + length + LP` recalibration: `12.77` MAE, `p = 0.001`).**
9. **Are improvements statistically supported?**  
   Against `E1–E5`, yes (`p < 0.0001`). Against `E9` (no-token benefit), `E10` (shuffled-token benefit), and `E2b` (non-token recalibration), **no** (`p = 0.621`, `p = 0.268`, and `p = 0.001` in favor of `E2b`).
10. **Does the improvement depend on token features?**  
    **No.** Removing token features (`E9`) or shuffling them within `LP × length` strata (`E10`) leaves MAE (`13.127` and `13.124` vs `13.110`) and selection accuracy (`61.1%` and `61.0%` vs `61.3%`) statistically unchanged.
11. **Is this research direction sufficiently differentiated from existing work?**  
    **Not in its current form.** Two-stage expected-benefit selection between `Qs` and `Qc` is a direct special case of **two-stage regression learning-to-defer** (Mao, Mohri, & Zhong, ICML 2024). Without a genuine token-signal gain, it is neither empirically compelling nor algorithmically novel.
12. **Should we proceed, modify, or reject the proposed architecture?**  
    **NO-GO on BA-CSQE with MiniLM-L12.** Do **not** build or train a full BA-CSQE architecture on MiniLM-L12. If you still wish to pursue signal-conflict QE on IndicQE-APE, **pivot/modify** to:
    - First fix the codebase bugs (`B1–B4`) and train a stronger backbone (`XLM-R-Base/Large` or `InfoXLM`) using the full `87,253`-row `train.parquet` (on GPU) until Word-level Token AUROC exceeds `0.75+` consistently across seeds.
    - Only then re-run `analyze_token_usefulness.py` and `benefit_pilot.py` to test whether *high-accuracy* token predictions pass the `E9`/`E10`/`E2b` negative controls—or investigate **language- and length-conditioned calibration** directly, which already gave `+0.20` Pearson (`0.35 → 0.55` on val) for free!
