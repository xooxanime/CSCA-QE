# Morphological Fertility & Subword Fragmentation Analysis (Phase G)

From [morphological_stats.csv](file:///c:/Users/asus/OneDrive/Music/nlp_f/experiments/bicas_qe/morphological_stats.csv) on `Full2443`:

| Language Pair | Src Toks | MT Toks | Src Fertility (tok/word) | MT Fertility (tok/word) | `BiAlign_Omit` Mean | `BiAlign_FertNorm` Mean | `r(Omit, SrcFert)` | `r(Omit, Err)` | `r(FertNorm, Err)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en-gu` | 30.0 | 34.5 | 1.51 | 2.00 | 0.233 | -0.018 | +0.012 | -0.015 | +0.002 |
| `en-hi` | 31.0 | 35.8 | 1.50 | 1.60 | 0.213 | -0.038 | -0.058 | -0.028 | -0.013 |
| `en-ml` | 24.4 | 31.8 | 1.49 | **2.55** | 0.257 | +0.012 | +0.169 | +0.095 | +0.109 |
| `en-mr` | 32.6 | 33.6 | 1.42 | 2.03 | 0.326 | +0.073 | -0.120 | -0.003 | +0.014 |
| `en-ta` | 27.2 | 29.7 | 1.48 | **2.48** | 0.239 | -0.010 | -0.151 | +0.042 | +0.047 |
| `en-te` | 26.9 | 30.0 | 1.54 | **2.42** | 0.251 | -0.000 | -0.081 | -0.376 | -0.378 |
| `et-en` | 25.0 | 24.3 | **2.07** | 1.40 | 0.160 | -0.092 | +0.158 | +0.244 | +0.252 |
| `ne-en` | 25.1 | 23.0 | **1.86** | 1.41 | 0.101 | -0.151 | +0.048 | -0.242 | -0.217 |
| `si-en` | 30.8 | 22.7 | **2.11** | 1.42 | 0.100 | -0.141 | +0.139 | -0.033 | -0.000 |

## Key Linguistic & Proxy Findings
1. **Explicit Proxy Limitation:** Ground-truth morphological parses are unavailable for these 9 pairs; we use subword fertility (`subwords / whitespace_words`) and log length ratio as **tokenization proxies**, not true morphological complexity.
2. **Sharp Script/Direction Fertility Asymmetry:**
   - Agglutinative Dravidian targets (`en-ml`, `en-ta`, `en-te`) have high MT subword fertility (`2.42–2.55` tokens/word vs English source `1.48–1.54`).
   - Unseen `X-en` sources (`et-en`, `ne-en`, `si-en`) have high source fertility (`1.86–2.11`) and low English MT fertility (`1.40–1.42`).
3. **Why `BiAlign_Omit` (`1 - max cos`) Failed Across Directions:**
   - `BiAlign_Omit` is `0.213–0.326` on `en-X` vs `0.100–0.160` on `X-en`—the opposite of error (`MAE 14.36` vs `31.81`)!
   - Linear fertility normalization (`BiAlign_FertNorm`) slightly improves `et-en` (`+0.244 -> +0.252`) and `en-ml` (`+0.095 -> +0.109`), and reduces `ne-en` negative bias (`-0.242 -> -0.217`), **but does not fix** the directional cosine asymmetry (`Unseen r = -0.1148`).
4. **Implication for `BICAS-QE`:** Any trained `BICAS-QE` model **must drop raw `1 - max cos` (`u_omit`)** or replace it with **bidirectional attention entropy** + **direction-calibrated normalization**, because raw max-cosine alignment is systematically confounded by subword fertility and directional embedding norms.
