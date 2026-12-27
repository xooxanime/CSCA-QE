# Phase B — Critical Code Review & Forensic Bug Audit

All findings below were verified directly against the original source files. **No original source files were modified.**

---

## 1. Severity Summary Table

| ID | Severity | File & Lines | Issue | Impact |
|---|---|---|---|---|
| **B1** | **CRITICAL** | `experiments/csca_qe_v21/src/adaptive_consistency_v21.py:64-85`, `experiments/csca_qe_v2/src/adaptive_consistency.py:69-94` | **Unannotated examples treated as `bad_density = 0` in consistency loss** | ~60% of training rows lack `wtag` (`token_mask` all False). `denom.clamp(min=1e-6)` sets `bad_density=0` and `mapped_density=sqrt(1e-6)=0.001`. Neither `loss_pointwise` nor `loss_concordance` masks them out, pushing `da_pred_norm -> 1.0` (DA=100) on unannotated segments and polluting pairwise concordance comparisons. |
| **B2** | **CRITICAL** | `experiments/csca_qe_v21/src/adaptive_consistency_v21.py:89-97`, `experiments/csca_qe_v2/src/adaptive_consistency.py:100-112` | **Dead gradients in concordance loss & unregularized gate collapse** | When `stop_token_grad=True`, `mapped_density` is detached and `pair_mask = score_diff > 0.05` is a boolean mask. Thus `loss_concordance` transmits **zero gradient** to both `da_pred_norm` and `token_logits`. It only updates `gate_param`, and because `total_loss = sigmoid(gate_param) * (...)` has no penalty keeping the gate open, gradient descent collapses `gate_param -> -∞`. |
| **B3** | **HIGH** | `experiments/csca_qe_v22/src/evaluate_v22.py:89`, `v22_exp{1,2}_*_metrics.json` | **Threshold calibration hits lower boundary `0.25`, producing degenerate BAD-F1** | All 4 v2.2 runs hit `val_optimal_threshold = 0.25`, the hard lower bound of `np.arange(0.25, 0.72, 0.02)`. In `v22_exp2` (AUROC **0.4807**, worse than random), `th=0.25` labels **83.5%** of tokens BAD (`TP=6534, FP=10177, TN=1911, FN=1394`), yielding an artifactually inflated `BAD-F1 = 0.5304`. At `th=0.50`, `v22_exp2` predicts **1 BAD token out of 20,016** (`BAD-F1 = 0.00025`). |
| **B4** | **HIGH** | `experiments/csca_qe_v22/src/model_v22.py:160-163`, `v22_exp2_full_csca_s42_metrics.json` | **Heteroscedastic NLL variance collapse & inverted uncertainty** | On `[0,1]` normalized targets, optimal `s = log(err^2)` approaches the clamp `-5.0` (`exp(-s) ≈ 148`), driving training `avg_loss` to **`-25.83 → -36.76`**, amplifying outlier squared-error gradients by ~148×, and distorting encoder representations. Result: `unc_error_spearman = -0.0494` (inverted), 90% coverage = `0.668` (under-covered), Token AUROC collapses `0.5774 → 0.4807`. |
| **B5** | **HIGH** | `src/model.py:48-55, 86`, `src/evaluate.py:61-75`, `results/metrics/e1_regression_metrics.json` | **Untrained token head evaluated in regression-only baseline E1** | Even when `token_weight = 0.0` (`configs/baseline.yaml`), `CSCAQEModel` instantiates and runs `self.token_head`, and `evaluate_model` unconditionally computes `argmax(token_logits)` against ground-truth `wtag`. Thus E1's reported `BAD-F1 = 0.1188` is pure random noise from an untrained head (val trajectory: `0.1738` → `0.0555`). |
| **B6** | **HIGH** | `src/consistency_loss.py:33-78` | **Bidirectional consistency collapses token BAD-F1 in v1 E3 (`0.3880 → 0.0850`)** | Neither `e_hat` nor `p_bar` is detached. Because mean training DA ≈ 76.1 (`e_hat ≈ 0.24`), pushing expected BAD density toward `e_hat` pushes token logits toward OK, overriding class-weighted CE (`[1.0, 3.5]`). `recall_bad` plunges from **`0.3419 → 0.0462`** while `recall_ok` jumps `0.7240 → 0.9731`. |
| **B7** | **MEDIUM** | `src/tokenizer.py:78-89` | **Subword label duplication & length-weighted metrics** | Word-level `OK`/`BAD` labels are copied to **every subword** of a word. Because Indic words fragment into many subwords under MiniLM's multilingual vocabulary, long/rare words receive disproportionately higher loss weight and inflate token counts (`20,016` subwords vs fewer true words), biasing `BAD-F1`, `AUROC`, and `AUPRC`. |
| **B8** | **MEDIUM** | `src/tokenizer.py:66-70, 86` | **`<EOS>` tag truncation & silent fallback mapping** | When `mt_tokens` contains trailing `"<EOS>"` (`662/662` annotated val rows, `958/960` annotated train rows), `tokenizer.py` strips `"<EOS>"` and truncates `tags[:len(words)]` (preventing length mismatch, though silently discarding the `<EOS>` tag). Line 86 maps `tag == "BAD"` to `1` and *everything else* to `0` (safe only because we verified unique tags in val are `{'OK', 'BAD'}`). |
| **B9** | **MEDIUM** | `src/token_head.py:65-67` | **Broken focal loss in v1 (`use_focal=True`)** | Computes `ce_loss = F.cross_entropy(..., weight=class_weights)` and then `pt = torch.exp(-ce_loss)`, yielding a class-weighted `pt` instead of true unweighted probability `p_t`. (Fixed in v2.1/v2.2 `TokenFocalLoss` in `focal_loss_v21.py`.) |
| **B10** | **MEDIUM** | `experiments/csca_qe_v22/src/train_v22.py:97-99` | **Validation subset varies by seed** | `val_sample = df_val.sample(n=1000, random_state=seed)` uses only 1,000 of 3,081 val rows—and a **different** subset for each seed (`42, 43, 44`)—for checkpointing, affine calibration, temperature scaling, and threshold tuning. |
| **B11** | **MEDIUM** | `experiments/csca_qe_v22/v22_comparison.csv`, `v22_final_report.md` | **Misreported epoch counts & inconsistent cross-version comparison** | `v22_comparison.csv` reports `5` epochs for `E1–E5` (actually **2** epochs per `configs/*.yaml` and `train_log.json`) and `5` epochs for `E6` (actually **3** epochs per `e6_strong_backbone_metrics.json`). Cross-version comparisons also confound pooling (`[CLS]` vs mean vs attn), `max_length` (96 vs 128), `batch_size` (16 vs 32), `lr` (`3e-5` vs `5e-5`), sampling (shuffle vs LP-balanced), and epochs (2 vs 3). |
| **B12** | **MEDIUM** | `src/train.py:52-66`, `train_v22.py:91-95` | **Pooled evaluation mixes seen `en-X` and unseen OOD `X-en` directions** | The matched 2,500 slice (`2,443` valid DA) combines 6 seen `en-X` pairs (`mean DA 60–77`) with 3 unseen reverse-direction pairs (`et-en 54.1, ne-en 36.4, si-en 51.1`). Consequently, `v22_exp2` actually beats `v22_exp1 (s42)` in **macro within-language Pearson** (`0.2751` vs `0.2240`), yet drops sharply in pooled Pearson (`0.1971` vs `0.2708`) purely due to severe OOD mean offset collapse on `ne-en` (pred `80.2` vs true `36.4`, MAE `44.1`) and `si-en` (pred `82.5` vs true `51.1`, MAE `32.5`). |
| **B13** | **LOW** | `src/metrics.py:130-165` | **One-sided bootstrap & non-source-grouped resampling** | `paired_bootstrap_test` computes one-sided `p = mean(diffs <= 0)` and resamples individual rows rather than source-sentence groups (despite internal duplicate sources: 125 in val, 408 in test). |
| **B14** | **LOW** | `src/tokenizer.py:42-63` | **Inference dependency on `mt_tokens` column** | When `mt_tokens` is present in the parquet file, `QETokenizer` uses it (punctuation-tokenized, matching `wtag`), whereas pure inference without `mt_tokens` falls back to `mt.split()` (different token boundaries). In `val.parquet`, `len(mt_tokens)-1` differs from `len(mt.split())` on most rows (e.g., 13 vs 10 words). |

---

## 2. Specific Questions Answered

1. **Why did token BAD-F1 drop from `0.3880` (E2) to `0.0850` (E3) under two-way consistency?**  
   In `src/consistency_loss.py:33-78`, gradients flow into **both** the sentence head and the token head. Because mean training DA is `76.09` (`e_hat ≈ 0.239`), the consistency term drives `expected_bad_density` downward, overpowering `TokenLoss` and pushing token probabilities below the fixed `0.50` argmax threshold. `recall_bad` collapsed from `0.3419` to `0.0462` (`precision_bad` rose `0.4485 → 0.5298`; predicted BAD count fell from `5,723` to `655`).
2. **Why does `v22_exp2` have AUROC ≈ `0.4807`?**  
   Two compounding bugs: (a) **Heteroscedastic NLL variance collapse** (`s → -5.0`, `avg_loss → -36.76`, amplifying outlier gradients by ~148×) destabilizes the shared encoder, and (b) **unmasked consistency** (`adaptive_consistency_v21.py:64-85`) treats ~60% unannotated rows as `bad_density = 0`. Meanwhile, its reported `BAD-F1 = 0.5304` is purely a threshold artifact at the lower bound `th = 0.25` (83.5% predicted BAD).
3. **Why does the regression-only baseline E1 report a token BAD-F1 of `0.1188`?**  
   `src/model.py` always creates and forwards `self.token_head`, and `src/evaluate.py` unconditionally evaluates `argmax(token_logits)` against `wtag` even when `token_weight = 0.0`.
4. **Does the existing concordance loss propagate useful gradients to the intended heads?**  
   - **In v1 (`src/consistency_loss.py:65-75`):** Yes, gradients flow to both heads (no detach), causing harmful token suppression.  
   - **In v2/v2.1/v2.2 (`adaptive_consistency_v21.py:89-97`):** **No.** Because `bad_probs` is detached when `stop_token_grad=True` and `pair_mask` is a non-differentiable boolean (`score_diff > 0.05`), `loss_concordance` sends **zero gradient** to both `da_pred_norm` and `token_logits`; it only pushes `gate_param` downward.
5. **Does the consistency mask interpret unannotated examples as zero BAD density?**  
   - **In v1 (`src/consistency_loss.py:48`):** No, v1 properly filters with `valid_examples = (token_targets >= 0).any(dim=-1)`.  
   - **In v2/v2.1/v2.2 (`adaptive_consistency_v21.py:64-85`, `adaptive_consistency.py:69-94`):** **Yes!** This is a severe regression introduced in v2 and inherited by v2.1 and v2.2.

---

## 3. Clean Checklist Audit (Other Potential Bugs Verified OK)

- **Sentence score normalization (0–1 vs 0–100):** Verified consistent within each version (`v1`: raw `[0,100]` throughout; `v2/v2.1/v2.2`: normalized `[0,1]` in loss, `*100` on output).
- **Label mapping `OK/BAD`:** `OK=0`, `BAD=1`, ignored=`-100`. Verified unique non-null tags in `val` are `{'OK', 'BAD'}`.
- **Source/padding/special tokens excluded from token loss & metrics:** Verified via `token_labels = [-100] + [-100]*src + [-100] + mt_labels + [-100]` and `ignore_index=-100`.
- **Missing DA scores treated as zero?** Verified **NO** (`valid_da = ~torch.isnan(da_mean)` in all versions).
- **Cross-split UID/source leakage:** Verified **0** UID overlap and **0** source-sentence overlap between `train_raw`, `val`, and `test`/`challenge`! (Small MT-string overlaps of 4–19 strings reflect short identical target phrases.)
- **Threshold/calibration fitted on test set?** Verified **NO** in v2.1 and v2.2 (fit strictly on `val_sample`).
- **Pearson/Spearman calculations:** Verified mathematically correct in `src/metrics.py` and `evaluate_v22.py`; pooled vs macro are separately computed, though cross-model tables sometimes highlight pooled `r` without clarifying the seen+OOD mix.
- **Standalone Fix Recommendations (not applied to original files):**
  1. Mask `loss_pointwise` and `loss_concordance` to `valid_tok = token_mask.any(dim=1)` in `adaptive_consistency_v21.py`.
  2. Replace boolean-masked concordance loss with differentiable pairwise ranking using detached `bad_density` on annotated rows only, and remove or bound `gate_param` (e.g., fixed warmup schedule).
  3. Replace unbounded `[0,1]` heteroscedastic NLL with Smooth L1 or variance-regularized beta-NLL.
  4. Aggregate subword probabilities to **word level** before computing token metrics and consistency density.
  5. Do not instantiate/evaluate `token_head` when `token_weight == 0`.
  6. Use **full `val.parquet` (3,081 rows)** identically across all seeds, with source-grouped bootstrap for significance tests.
