import pandas as pd
import numpy as np

lp = pd.read_csv("research_architecture/cf_qe_validation/language_pair_results.csv")
print("=== LANGUAGE PAIR RESULTS ===")
for model, split in [
    ("MiniLM_v22_s42", "Full2443"),
    ("MiniLM_v22_s43", "Full2443"),
    ("MiniLM_v22_s44", "Full2443"),
    ("E6_XLMR_Base", "Full2443"),
    ("COMETKiwi_InfoXLM_L", "Probe300"),
]:
    sub = lp[(lp["Model"] == model) & (lp["Split"] == split)]
    if sub.empty:
        continue
    piv_r = sub.pivot(index="Language_Pair", columns="Condition", values="Pearson_r")
    piv_mae = sub.pivot(index="Language_Pair", columns="Condition", values="MAE")
    piv_mean = sub.pivot(index="Language_Pair", columns="Condition", values="Pred_Mean")
    cols = [c for c in ["Original", "Target_Only", "Shuffled_Source", "Source_Masked", "Source_Length_Ctrl"] if c in piv_r.columns]
    print(f"\n--- {model} ({split}) PEARSON_r ---")
    print(piv_r[cols].round(4).to_string())
    print(f"Macro Avg r:\n{piv_r[cols].mean().round(4).to_string()}")
    print(f"\n--- {model} ({split}) MAE ---")
    print(piv_mae[cols].round(2).to_string())
    print(f"\n--- {model} ({split}) Pred_Mean ---")
    print(piv_mean[cols].round(2).to_string())
