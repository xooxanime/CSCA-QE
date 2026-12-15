# FINAL ARCHITECTURE RESEARCH GAP & HOSTILE REVIEWER AUDIT

---

## Part 1: Answering the 12 Core Questions

1. **Most important unresolved architectural problem in multilingual QE**: Concatenated `[CLS] src [SEP] mt` encoders collapse **target-side monolingual fluency** and **source-grounded semantic adequacy** into a single vector where target fluency and language-direction identity dominate.
2. **What current architectures fail to represent**: They fail to isolate **source-grounded semantic correspondence** from **target-only plausibility**, and they represent **language-direction identity** (`7.77%` variance, `90.08%` separability) far more strongly than **translation quality** (`2.43%` variance).
3. **Evidence supporting that claim**: Our zero-training probe (`probe_bottlenecks.py`, `n=300`) shows **`Target-Only ('', mt)` achieves `r = 0.3864` vs. `Original (src, mt)` `r = 0.2653`**, and `Shuffled (wrong_src, mt)` still predicts `mean = 74.69` (`r = 0.1910`).
4. **Strongest architectural research gap**: **CF-QE (Counterfactual Fluency-Adequacy Residual Factorization)** (`8.10/10`) — structurally orthogonalizing the joint `(src, mt)` representation against the model's own target-only fluency vector `z('', mt)` and enforcing a source-foil counterfactual margin.
5. **Closest existing architecture**: *Behnke et al. (ACL 2022)* (partial-input bias diagnosis), *Contrastive QE (ACL 2022)* (fluent target-side negatives), and *SiameseTransQuest (COLING 2020)*.
6. **What exactly is different**: Instead of only adding target-side negative pairs in a loss, **CF-QE** performs **in-architecture orthogonal projection** $\mathbf{z}_{\text{adeq}} = \mathbf{z}(\text{src}, \text{mt}) - \text{proj}(\mathbf{z}(\text{src}, \text{mt}),\, \text{stopgrad}(\mathbf{z}(\emptyset, \text{mt})))$ so target-only fluency is geometrically removed before the regression head.
7. **Why the difference matters**: If `Target-Only` is structurally projected out, the regression head **cannot** rely on English fluency to score `ne-en`/`si-en` at `75–85` DA.
8. **New capability provided**: Explicit separation between monolingual target fluency and bilingual adequacy, measurable via the **Source-Necessity Gap** $\Delta r_{\text{src}} = r(\text{src}, \text{mt}) - r(\emptyset, \text{mt})$.
9. **How it can be measured**: (a) $\Delta r_{\text{src}}$ flipping from negative (`-0.1211` in `v22_exp1`) to strongly positive, (b) `Shuffled` foil drop (`|orig - shuf|`), and (c) unseen `X-en` correlation/MAE.
10. **Smallest experiment to validate it**: 2-epoch CPU training of `CF-QE` vs. `v22_exp1` on `train.parquet` (2,400 rows, ~25 min) + 300-sample source-ablation probe.
11. **What would falsify the hypothesis**: If projecting out `z('', mt)` fails to flip $\Delta r_{\text{src}} > 0$ or degrades `en-X` / `X-en` Pearson correlation compared to `v22_exp1`.
12. **Suitable for a serious research publication?**: **Only if** the 2-epoch MVE validates both $\Delta r_{\text{src}} > 0$ and real test correlation gains; *as a proposal alone without MVE results, not yet.*

---

## Part 2: Hostile Reviewer Audit

### Reviewer 1 — Architecture Expert
- **Criticism**: *"Orthogonalizing `z(src, mt)` against `z('', mt)` is just a projection layer + contrastive margin on top of a frozen MiniLM backbone. How is this not just a minor variant of SiameseTransQuest or Contrastive QE (ACL 2022)?"*
- **Evidence & Honest Response**: **Partially valid.** Contrastive QE (*ACL 2022*) uses a contrastive loss against fluent negatives, and orthogonal projection is a standard linear operation. **CF-QE's only defensible distinction** is combining *structural subtraction of the model's own target-only forward pass* with a *source-foil counterfactual margin*, specifically tested against Contrastive QE as a matched baseline. If `CF-QE` does not beat Contrastive QE on $\Delta r_{\text{src}}$ and `ne-en`/`si-en`, Reviewer 1 is right and we should reject it.

### Reviewer 2 — Machine Translation QE Expert
- **Criticism**: *"COMETKiwi (560M InfoXLM-Large) already achieves `r = 0.6698` and `Cross-Lingual r = 0.9128` on your exact same 2,500 IndicQE-APE test slice! Your target-fluency shortcut (`Target-Only r = 0.3864`) might simply be an artifact of using a tiny 118M sentence-paraphrase model (`MiniLM-L12`) trained on only 2,400 rows."*
- **Evidence & Honest Response**: **Critically valid — this is the single strongest objection.** We have **not** tested whether `COMETKiwi` or `XLM-R-Base` (`E6`) exhibits the same `Target-Only > Original` inversion. Before claiming `CF-QE` solves a *general* QE architectural flaw (rather than a `MiniLM-L12` / 2.4k-data flaw), we **must** run the exact same `probe_bottlenecks.py` source-ablation test on `E6 (XLM-R-Base)` and `COMETKiwi`!

### Reviewer 3 — Statistical & Experimental Expert
- **Criticism**: *"Your `train.parquet` has only 2,400 rows (1,440 missing joint `DA+wtag`), `en-te` has near-zero signal even for COMETKiwi (`r=0.1666`), and `ne-en`/`si-en` have shifted DA means (`36.4/51.1`). Even if `CF-QE` removes fluency bias, `MiniLM-L12` has no `ne-en`/`si-en` calibration anchor—so how will you separate genuine adequacy gains from random seed variance?"*
- **Evidence & Honest Response**: **Valid.** That is why our MVE requires: (1) **3-seed validation** (`42, 43, 44`), (2) **$B=5,000$ paired stratified bootstrap** with Holm-Bonferroni correction, (3) reporting **within-LP Pearson** separately from **pooled Pearson**, and (4) reporting `Source-Necessity Gap` $\Delta r_{\text{src}}$ directly.
