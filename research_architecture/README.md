# Architectural Research Discovery (`research_architecture/`)

This directory contains a **zero-training, Devil Mode architectural investigation** into the true representation bottlenecks of multilingual Indic MT Quality Estimation.

## Key Empirical Discovery
Probing frozen `v22_exp1_attn_focal` (`MiniLM-L12`) on `IndicQE-APE` (`probe_bottlenecks.py`) revealed two smoking-gun bottlenecks:
1. **Target-Fluency Shortcut**: `Target-Only ('', mt)` achieves **`r = 0.3864`** — **higher** than `Original (src, mt)` (`r = 0.2653`) — while `Shuffled (wrong_src, mt)` still yields `mean = 74.69` (`r = 0.1910`).
2. **Direction-Identity Dominance**: `Z_ev` has **`90.08%`** linear separability between `en-X` and `X-en` and **`3.2×`** more variance explained by Language-Pair ID (`7.77%`) than Human DA (`2.43%`).

## Files
1. `failure_to_architecture_analysis.md` — What v1–v2.2 & C2 failures prove about architectural assumptions
2. `architecture_evidence.md` — Zero-training probing measurements (`probe_bottlenecks.py`)
3. `architecture_landscape.md` & `related_architecture_matrix.csv` — 7 architecture families mapped
4. `missing_capability_analysis.md` — Questions A–D on what models cannot distinguish or route
5. `novelty_collision_audit.md` — Collision tests against verified ACL/EMNLP/TACL/WMT papers
6. `architecture_candidates.md` — 12 distinct architectural directions with Mermaid diagrams & 8-part gaps
7. `architecture_ranking.csv` & `top_five_architectures.md` — Weighted 1–10 ranking
8. `top_three_research_proposals.md` — Full technical proposals for `CF-QE`, `EditSev-QE`, and `Anchor-QE`
9. `FINAL_ARCHITECTURE_RESEARCH_GAP.md` — 12 answers + **3 Hostile Reviewer critiques**
