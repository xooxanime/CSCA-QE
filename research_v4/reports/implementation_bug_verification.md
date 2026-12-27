# Phase 2: Implementation Bug Verification

All 7 executable unit tests in [test_bugs_and_fixes.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/tests/test_bugs_and_fixes.py) passed (`Ran 7 tests in 7.427s, OK`).

| Test | Bug / Property Verified | Observed Measurement | Corrected Module (`research_v4/`) |
|---|---|---|---|
| **Test 1** | Missing token annotation masking in mixed batches | Adding 2 unannotated rows to 2 annotated rows shifts `RefinedAdaptiveConsistencyLoss` by `> 0.01`; `CorrectedAdaptiveConsistencyLoss` is invariant (`diff = 0.0`). | `CorrectedAdaptiveConsistencyLoss` (`valid_examples = token_mask.any(dim=1)`) |
| **Test 2** | Concordance gradient flow ([gradient_diagnostics.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/gradient_diagnostics.csv)) | Original concordance term gives `da_grad_norm = 0.0` (None) and nonzero `gate_grad_norm`; corrected concordance gives nonzero `da_grad_norm` while keeping `token_head_grad = 0.0` when `stop_token_grad=True`. | Differentiable concordance conditioned on detached `dens_diff > 0.05` |
| **Test 3** | Unbounded gate collapse | Under 40 SGD steps (`lr=1.5`), original `gate` drops monotonically below `0.5 × init_gate`; corrected `min_gate=0.10` stays `>= 0.10`. | `fixed_gate` or `min_gate` lower bound |
| **Test 4** | Heteroscedastic NLL variance collapse ([uncertainty_collapse_stats.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/results/uncertainty_collapse_stats.csv)) | In saved `v22_exp2` on `val.parquet`, `log_var` mean is **< -3.5** (collapsed near `-5.0` clamp), confirming actual collapse rather than mere theoretical possibility. | Clamp `[-3.0, 3.0]` or use Smooth L1 |
| **Test 5** | Token threshold boundary artifact | `v22_exp2` `BAD-F1` at `0.50` is `< 0.01` (`0.0000` on val) vs `> 0.35` at `0.25` despite near-random AUROC. | Report AUROC/AUPRC + precision/recall at fixed & calibrated thresholds |
| **Test 6** | Untrained token head in regression-only models | `CorrectedCSCAQEModel(token_weight=0.0)` sets `token_head = None` and `token_logits = None`. | Explicit `None` guard |
| **Test 7** | Word-to-subword alignment across all 6 Indic LPs | Verified `len(tags) >= len(words) > 0` and tags `∈ {'OK', 'BAD'}` across `en-{gu,hi,ml,mr,ta,te}`. | Preserved `mt_tokens` alignment |

The controlled retraining matrix `R1–R8` is defined in [retraining_matrix.py](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v4/models/retraining_matrix.py) (not executed to avoid unauthorized expensive retraining).
