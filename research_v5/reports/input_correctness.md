# Phase 3: Data & Input Correctness Verification

**Files:** [input_correctness_examples.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/input_correctness_examples.csv), [input_correctness_summary.json](file:///c:/Users/asus/OneDrive/Music/nlp_f/research_v5/results/input_correctness_summary.json).

All programmatic checks passed across `60` inspected examples (`10` per language pair × 6 LPs) for both **MiniLM v2.2 Exp1 s42** and **XLM-R-Base v2 E7**:

| Check | Result |
|---|---|
| Source & MT pairing from `val.parquet` | Verified (`3,050` valid DA rows) |
| Tokenizer sequence format & separator tokens | Verified (`>= 2` `[SEP]`/`</s>` tokens present, `attention_mask == 1` on all non-pad tokens) |
| Truncation rate at `max_length = 128` (full val) | **`6.59%`** (`201 / 3,050` valid DA rows) |
| Modified MT changes `input_ids` | **`100%` (`60/60`) True** |
| Modified MT changes encoder hidden states | Verified (`mean cosine = 0.9620` MiniLM, `0.8989` XLM-R) |
| Eval mode determinism (`model.eval()`) | Verified (`|q_o - q_o2| < 1e-5` on repeated forward passes) |
| Checkpoint loading | `missing_keys = []`, `unexpected_keys = ["consistency_loss_fn.gate_param"]` (training-only param) |

**Conclusion:** Poor mismatch discrimination is **not** caused by a tokenization, caching, or forward-pass bug; the MT text genuinely enters the transformer and alters hidden representations.
