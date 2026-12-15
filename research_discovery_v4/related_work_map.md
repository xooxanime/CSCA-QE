# Related Work Map — Connecting QE, Language Generalization, Reliability, and Sufficiency

```mermaid
flowchart TB
    subgraph QE["Multilingual MT QE & Indic Benchmarks"]
        COMET["COMET / COMETKiwi / xCOMET\n(Rei et al. 2020-23; Guerreiro et al. 2024)"]
        TQ["TransQuest / UniTE / DirectQE\n(Ranasinghe 2020; Wan 2022; Cui 2021)"]
        IND["IndicQE-APE & WMT23-24 QE\n(Blain 2023; Zerva 2024; Kanojia 2026)"]
    end

    subgraph RQA["RQ-A: Quality vs. Language Identity"]
        INV["DANN / INLP / LEACE\n(Ganin 2016; Ravfogel 2020; Belrose 2023)"]
        LIM_A["Zhao et al. (2019) Bound &\nLocatello et al. (2019)"]
        DRO["GroupDRO / MAD-X / Behnke et al.\n(Sagawa 2020; Pfeiffer 2020; Behnke 2022)"]
    end

    subgraph RQB["RQ-B: Conditional Reliability & Abstention"]
        UQ["MCD / Ensembles / Heteroscedastic / Evidential\n(Glushkova 2021; Zerva 2022; Amini 2020)"]
        DIST["SNGP / Mahalanobis OOD\n(Liu 2020; Lee 2018)"]
        CONF["Conformal Eval & SelectiveNet\n(Zerva & Martins 2024; Gibbs 2025; Geifman 2019)"]
    end

    subgraph RQC["RQ-C: Evidence Sufficiency"]
        INFO["VIB / V-Information / PVI\n(Alemi 2017; Xu 2020; Ethayarajh 2022)"]
        COV["BERTScore / Hallucinations / Rationales\n(Zhang 2020; Guerreiro 2023; Lei 2016)"]
    end

    QE -->|"Pooled r confounds LP shift\n(Fomicheva & Specia 2019)"| RQA
    INV -->|"Blocked when P(Y|LP) shifts"| LIM_A
    UQ -->|"Confident when wrong on unseen X-en"| CONF
    DIST -->|"Measures input OOD, not adequacy evidence"| RQB
    INFO -->|"PVI needs Y at test time"| RQC
    COV -->|"Token alignment without abstention"| RQC
    RQA & RQB & RQC -->|"MISSING CAPABILITY:\nTest-Time Evidence-Sufficient\nConditional Reliability"| GAP["Target Architecture Gap"]
```

## Key Structural Disconnects Across Subfields
1. **QE $\leftrightarrow$ Language Invariance:** Existing QE models pool all languages into a shared `[CLS]` / scalar-mix vector, encoding LP identity strongly (`59.68%` probe acc), while blind erasure (DANN/INLP) violates Zhao et al. (2019) when $P(\text{DA} \mid \text{LP})$ shifts (`70.09` vs `47.20`).
2. **QE Uncertainty $\leftrightarrow$ Conformal / Selective Prediction:** Existing QE uncertainty (Glushkova 2021, Zerva 2022, CSCA-QE `v22_exp2`) is **uncalibrated on unseen `X-en`**, and Mondrian conformalization (Zerva & Martins 2024) requires calibration labels from every test language pair.
3. **Evidence Sufficiency $\leftrightarrow$ Uncertainty:** Distance-based OOD (SNGP/Mahalanobis) measures *input-space* familiarity (e.g., unseen script), not *source-target alignment sufficiency*. Conversely, PVI (Ethayarajh 2022) measures usable evidence but requires ground-truth $Y$. **No QE architecture measures test-time source-target evidence sufficiency to drive conditional reliability and abstention.**
