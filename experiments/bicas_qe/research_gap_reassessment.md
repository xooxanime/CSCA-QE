# Phase A — Research Gap Reassessment (`BICAS-QE`)

Independent verification of `research_discovery_v4/` confirms all baseline empirical numbers:
- **Language-pair DA shift:** `en-X` DA mean = `70.09` ($N=1,867$), `X-en` DA mean = `47.20` ($N=576$, `ne-en = 36.40`). Adding `LP` to `DA` raises residual `|Error|` $R^2$ from `0.5776` to `0.6621`.
- **Confident-when-wrong collapse (`v22_exp2_full_csca_s42`):** `Seen MAE = 14.64`, `Unseen MAE = 34.38` (`ne-en = 44.13`), while `Seen Unc_Mean = 13.843 > Unseen Unc_Mean = 12.583`, and `Unseen Unc_Err_Spearman = -0.0933`.
- **Evidence omission insensitivity (`Probe300`):** `Unc_Mean` drops from `0.140` (`Original`) $\to$ `0.124` (`50% deletion`) $\to$ `0.116` (`100% deletion`) while `Pred_Mean` rises `75.69 -> 82.71`.

---

## Answers to the 7 Mandatory Phase-A Questions

### 1. What is the exact missing capability?
**Test-time, label-free source-target evidence sufficiency estimation coupled to conditional reliability.** Current QE models cannot distinguish between *"the translation is good/bad based on clear cross-lingual correspondence"* and *"the model lacks sufficient grounded source-target alignment evidence to make a reliable judgment"* (whether due to missing source content, unseen scripts/directions, or unaligned spans).

### 2. What do existing QE architectures already accomplish?
Large pretrained cross-encoders (`COMETKiwi`, `xCOMET`) achieve strong point-estimate adequacy correlation when given sufficient scale (`560M+`) and multilingual supervision, and `xCOMET` localizes fine-grained MQM error spans. Compact encoders (`MiniLM-L12`, `XLM-R-Base`) capture moderate within-LP ranking on seen `en-X` pairs (`Macro_r = 0.22–0.37`).

### 3. What is missing from their information-processing mechanism?
Existing QE encoders collapse all token states into a single `[CLS]` or scalar-mix pooled vector before regression/uncertainty prediction. This pooling discards **directional alignment completeness** (how much of the source is grounded in the MT and vice versa, and how diffuse/uncertain the cross-lingual token alignment is).

### 4. Why are ordinary uncertainty heads insufficient?
Unconstrained heteroscedastic variance heads (`log_var` MLP in `v22_exp2` and `E5`) are trained only on in-distribution residual magnitudes. Under unseen-direction shift (`X-en`), the MLP extrapolates with low variance (`12.583 < 13.843`) even as error doubles (`34.38`), producing negative uncertainty-error correlation (`-0.0933`).

### 5. Why is ordinary source-target cross-attention insufficient?
Standard Transformer self-attention across `[CLS] src [SEP] mt [SEP]` already performs implicit bidirectional token interaction—yet its pooled representation still fails to prevent overconfident errors (`MAE = 34.38`) and becomes *more* confident when 50%–100% of the source is deleted! Without explicit **coverage/residual readout and sufficiency-gated reliability**, ordinary cross-attention does not translate alignment gaps into abstention or widened uncertainty.

### 6. Why is language-aware calibration insufficient?
Global affine calibration cannot fix group-conditional errors (`ne-en` MAE `35.69` even after calibration), and **Mondrian / LP-conditional calibration** (Zerva & Martins, TACL 2024) requires labeled calibration data from every target language pair—which **does not exist** for zero-shot `X-en` directions.

### 7. What makes evidence sufficiency a separate problem from predictive uncertainty?
- **Predictive uncertainty** (epistemic/aleatoric) asks: *"How much variance is there in $p(y \mid x)$?"*—which in distance-based OOD models (`SNGP`, `Mahalanobis`) is dominated by **input-space novelty** (e.g., Devanagari/Sinhala script distance from `en-X`), flagging *every* unseen-language input uniformly regardless of whether individual sentences are well-aligned or poorly aligned.
- **Evidence sufficiency** asks: *"Does the input pair $(s, t)$ contain enough recoverable cross-lingual correspondence to support a quality judgment?"*—a relational property between $s$ and $t$, not a monolingual or script-distance property.
