# Final Devil Mode Verdict — Target-Fluency Shortcut & CF-QE Hypothesis

## 1. Final Decision (Section 11)

**Selected Decision:** **4. Apparent shortcut explained by input or evaluation confounds** *(specifically, a cross-pair pooling / Simpson's Paradox artifact in weakly-trained 2.4k models that completely disappears within individual language pairs and on COMETKiwi)*.

### Why This Is the Only Scientifically Defensible Choice:
1. **It is NOT a general QE architectural failure:** On `COMETKiwi` (`InfoXLM-Large`, 560M), `Original` (`r = 0.6785`, `MAE = 15.40`, `Macro Avg r = 0.6643`) dramatically outperforms `Target_Only` (`r = 0.3549`, `MAE = 30.76`), `Source_Masked` (`r = 0.2167`), and `Shuffled_Source` (`r = 0.1887`).
2. **Even on MiniLM-L12 and E6 XLM-R-Base, the "Target-Only > Original" finding is a Simpson's Paradox pooling artifact:**
   - Within individual language pairs, removing the source **reduces** Pearson $r$ in **8/9 LPs on `MiniLM_v22_s42`** (Macro Avg $r$: `0.2240 -> 0.1028`) and **9/9 LPs on `E6_XLMR_Base`** (Macro Avg $r$: `0.3728 -> 0.2141`).
   - `Seen_r` (`en-X`) drops under `Target_Only` in **every single seed and architecture** (`MiniLM s42: 0.3538->0.1491`, `s43: 0.4035->0.2746`, `s44: 0.4380->0.2402`, `E6: 0.4780->0.3485`, `COMETKiwi: 0.5953->0.2505`).
   - `MAE` worsens under `Target_Only` in all 3 MiniLM seeds (`18.48->21.06`, `19.19->21.08`, `18.57->22.75`), E6 (`19.08->19.49`), and COMETKiwi (`15.40->30.76`).
   - **Mechanism of the Illusion:** `Full2443` pools `en-X` (true DA mean `70.09`) with unseen `X-en` (true DA mean `47.20`). Under `Target_Only`, MiniLM and E6 shift `en-X` predictions upward (`~85`) and `X-en` predictions downward (`~72.7`), creating a spurious between-group correlation that inflates **pooled $r$** while **destroying within-LP adequacy**.

---

## 2. Mandatory Follow-Up Answers (Section 11)

### 1. Does CF-QE address a real architectural limitation?
**Not the limitation we initially hypothesized.** Source-conditioned QE cross-encoders (when properly trained, like COMETKiwi) do **not** suffer from an architectural inability to use the source. What *is* real in our 2.4k-trained `MiniLM` and `E6` models is:
- **Cross-direction calibration collapse** on unseen `X-en` (especially `ne-en` where `MiniLM` predicts `75.00` vs true DA `36.40`), and
- **High language-pair identity encoding** (`59.68%` 9-class LP probe accuracy; LP partial $R^2 = 0.0708$ vs DA partial $R^2 = 0.0160$; LP explains `+10.97%` additional residual `|Error|` variance).

### 2. Is the proposed residual factorization genuinely different from existing approaches?
**Partially, but not enough to justify a standalone architectural novelty claim.**
- The problem ("partial input bias / target-fluency over-reliance") was already studied by **Behnke, Fomicheva, & Specia (ACL 2022)** (*Bias Mitigation in Machine Translation Quality Estimation*).
- Orthogonal subspace erasure is standard (**INLP**, Ravfogel et al., ACL 2020).
- The proposed instance-wise `z_joint - proj(z_joint, stop_grad(z_target))` has two flaws: (a) `z_target = Encoder("", MT)` is an out-of-distribution empty-prefix representation (not in the same subspace as `z_joint`), and (b) rank-1 subtraction can erase legitimate fluency features needed for human DA.

### 3. What is the smallest experiment to validate it?
If one still wished to test whether removing target-only linear components helps **within-LP adequacy** (not pooled $r$), the smallest zero-training or minimal experiment would be:
- Fit a **post-hoc Ridge/OLS residualizer** predicting `z_joint` from `z_target` (or predicting `y_hat` from `(z_joint - W z_target)`) on the training set, and evaluate **within-LP Macro Avg Pearson $r$** and **Seen/Unseen MAE**—not pooled Pearson $r$.
- However, given that `Original` already beats `Target_Only` on within-LP $r$ (`0.2240` vs `0.1028` on MiniLM, `0.3728` vs `0.2141` on E6), the premise for subtracting `z_target` is weak.

### 4. Should CF-QE be implemented?
**No — do NOT implement CF-QE as currently proposed.** Implementing CF-QE to fix a "target-fluency shortcut" that is actually a cross-pair pooling confound would waste compute and target the wrong mechanism.

### 5. What would cause us to reject CF-QE?
**We have already triggered the rejection criteria:**
1. The target-only advantage **disappeared on COMETKiwi** (`0.6785 -> 0.3549`).
2. The target-only advantage **reversed within individual language pairs** on both MiniLM (`0.2240 -> 0.1028`) and E6 (`0.3728 -> 0.2141`).
3. `Original` already achieves better `MAE` and better `Seen_r` than `Target_Only` across all architectures and seeds.

**Recommended Pivot:** Instead of CF-QE, any future architectural work on 2.4k IndicQE models should address **unseen-direction calibration / language-pair shift** (e.g., why `ne-en` has `MAE = 39.55` and LP identity explains `59.04%` of residual error variance alongside DA) or **data-efficient adequacy grounding** (e.g., Behnke et al. 2022 counterfactual-source auxiliary tasks evaluated strictly via **within-LP Macro Avg $r$** and **MAE**).
