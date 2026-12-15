# Missing Architectural Capability Analysis

## Question A — What Can Existing QE Architectures Not Distinguish?
1. **Translation Fluency vs. Source-Grounded Adequacy**: Our probe (`probe_bottlenecks.py`) proved `v22_exp1` achieves `r = 0.3864` with **Target-Only `('', mt)`** vs. `r = 0.2653` with `(src, mt)`, and `mean = 74.69` even with a **shuffled wrong source**. Concatenated `[CLS] src [SEP] mt` encoders cannot structurally distinguish target fluency from source-target semantic correspondence.
2. **Language-Direction Identity vs. Quality Evidence**: `Z_ev` has **`90.08%`** linear separability for `en-X` vs `X-en` and **`3.2×`** more variance explained by Language-Pair ID (`7.77%`) than Human DA (`2.43%`).
3. **Error Existence (`OK/BAD`) vs. Error Importance**: Binary `wtag` density correlates at only `r = -0.1331` with `da_mean`.

## Question B — What Information Is Lost?
- Compressing all token states $\mathbf{H} \in \mathbb{R}^{L \times 384}$ into one 384-d vector $\mathbf{z}$ discards **asymmetric omission/hallucination asymmetry** (unaligned source tokens vs. unaligned target tokens) and **merges target-fluency features with cross-lingual alignment features**.

## Question C — What Information Is Confused?
- **Fluency $\leftrightarrow$ Adequacy** (evidenced by `Target-Only r = 0.3864 > Original r = 0.2653`).
- **Language Identity $\leftrightarrow$ Translation Quality** (evidenced by `90.08%` LP-direction separability and C2's failure when aligning `ne-en` to `train`).
- **Error Frequency $\leftrightarrow$ Error Severity** (evidenced by `r(DA, bad_ratio) = -0.0388` on `en-ta`).

## Question D — What Information Cannot Flow Correctly?
- **Source-Side Omission Evidence**: In `[CLS] src [SEP] mt` with single-vector pooling over all tokens, there is no explicit **source-token coverage bottleneck** forcing every content token in `src` to verify alignment in `mt` before producing a quality score.
