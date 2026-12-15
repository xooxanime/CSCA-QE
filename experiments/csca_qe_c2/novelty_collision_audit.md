# Novelty Collision Audit for Candidate C2

## 1. Closest Existing Methods Verified in Literature
1. **CORAL — Correlation Alignment** (*Sun, Feng, & Saenko, AAAI 2016*): Aligns second-order feature statistics between source and target domains using $\tilde{\mathbf{x}}_t = \mathbf{C}_s^{1/2}\mathbf{C}_t^{-1/2}(\mathbf{x}_t - \boldsymbol{\mu}_t) + \boldsymbol{\mu}_s$ (or source-to-target $\mathbf{C}_t^{1/2}\mathbf{C}_s^{-1/2}$) without target labels.
2. **BERT-Whitening** (*Su et al., 2021*): Centers and ZCA/PCA-whitens transformer sentence representations to fix anisotropy and improve retrieval/STS.
3. **Subspace Mean-Centering & Outlier-Dimension Removal in Multilingual Transformers** (*Chang et al., EMNLP 2022; Hämmerl et al., ACL/EMNLP 2023; Rajaee & Pilehvar, 2021*): Demonstrated that mean-centering aligns languages onto shared neutral subspaces and removing anisotropic outlier dimensions boosts zero-shot cross-lingual STS/retrieval.

## 2. Answering the 5 Collision Questions
1. **Which part is already established?**
   - Mean-centering, standardization, ZCA/PCA whitening, CORAL covariance alignment, and outlier-dimension removal are all **well-established** in domain adaptation and multilingual representation geometry.
2. **Which part, if any, is technically distinctive?**
   - Applying **source-manifold-preserving** (`target -> source` CORAL / outlier-filtered whitening) adaptation **specifically to a trained non-linear QE regression head** under **zero-shot cross-direction (`en-X` $\to$ `X-en`) DA score shift**, evaluated inductively on disjoint unlabeled pools.
3. **Does the proposed combination create a genuinely new QE-specific method?**
   - **No — not unless it outperforms standard CORAL and mean-centering AND reveals a QE-specific mechanism.** Combining mean-centering + outlier removal + regularized whitening is an incremental composition of existing linear feature-alignment tools.
4. **Is the contribution merely applying existing normalization methods to a new dataset?**
   - Unless C2 demonstrably beats standard CORAL (`Sun et al., 2016`) and simple mean-centering on unseen `X-en` QE without hurting `en-X`, it is **an existing domain-adaptation method applied to a new setting** (or an engineering improvement).
5. **What experiment would demonstrate a meaningful distinction?**
   - Head-to-head controlled comparison of `E0` (no adaptation), `E1` (mean-centering), `E2` (standardization), `E3` (regularized whitening), `E4` (outlier-dimension removal), `E5` (mean-centering + whitening), `E6` (Full C2), `ZCA`, `PCA`, and `CORAL` across all 3 seeds (`42, 43, 44`) on identical disjoint evaluation examples.
