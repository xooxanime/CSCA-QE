# Hostile Review — BICAS-QE Devil Mode 5.0

1. **Architecture Reviewer:**
   - *Critique:* "Your own frozen test disproved `u_omit` (`1 - max cos`, `-0.2428` overall, `-0.1257` unseen)! What remains—`BiAlign_Entropy` + `RBF-GP`—is just attention entropy combined with an SNGP-style kernel."
   - *Verdict:* **Valid.** `u_omit` must be removed or replaced. Any future `BICAS-QE` paper cannot claim `1 - max cos` works; its structural claim must rest on **learned bidirectional alignment entropy + latent distance**, and it must prove end-to-end training beats `SNGP` + `Mahalanobis` on natural `X-en`.

2. **MT QE Reviewer:**
   - *Critique:* "On `Unseen (X-en)`, `E5_NativeUnc` (`+0.1509`, `Excess_AURC = 13.56`) already beats your frozen `BiAlign_Entropy` (`+0.0685`, `Excess_AURC = 14.20`). And `Frozen_BiAlign_Entropy` fails on `en-ml` (`-0.2425`) and `en-ta` (`-0.1888`)!"
   - *Verdict:* **Valid.** On natural `X-en`, frozen `BiAlign_Entropy` only beats `E5` on `ne-en` (`+0.1904` vs `-0.0096`) and `si-en` (`+0.1161` vs `+0.0858` and `Excess_AURC 12.04` vs `12.07`), while trailing `E5` on aggregate `Unseen` (`+0.0685` vs `+0.1509`). A trained `BICAS-QE` **must** beat `E5_NativeUnc` on aggregate `Unseen` and fix Dravidian (`en-ml`, `en-ta`).

3. **Statistical Reviewer:**
   - *Critique:* "Frozen `BiAlign_Entropy` has `Unseen` 95% CI `[-0.0110, +0.1464]`—not yet statistically significant at $p < 0.05$ on aggregate `X-en`—and its pooled Spearman is `-0.2451`."
   - *Verdict:* **Valid.** We must not claim `Frozen_BiAlign_Entropy` is already statistically significant on aggregate `Unseen`. It is a **promising frozen signal** (`ne-en = +0.1904`, `Seen = +0.0752`) that requires trained cross-attention + group calibration.

4. **Multilingual NLP Reviewer:**
   - *Critique:* "`BiAlign_Omit` is confounded by subword fertility (`en-ml/ta/te` MT fertility `2.42–2.55` vs `X-en` `1.40–1.42`), and linear `FertNorm` failed to fix it (`-0.2316`)."
   - *Verdict:* **Valid.** Subword fertility asymmetry broke `u_omit` across directions. `BiAlign_Entropy` is far less sensitive to directional mean shifts within groups, though `en-ml` (`-0.2425`) and `en-ta` (`-0.1888`) still require morphology-aware normalization during training.
