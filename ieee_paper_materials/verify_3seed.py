import numpy as np, pandas as pd
df = pd.read_csv("experiments/csca_qe_v22/v22_experiment_registry.csv")
exp1 = df[df["experiment_id"].str.startswith("v22_exp1")]
for col in ["test_pearson_r", "test_spearman_rho", "test_mae_raw", "test_mae_cal", "macro_pearson_r", "bad_f1_temp_050", "bad_f1_calibrated", "token_auroc", "token_auprc"]:
    vals = exp1[col].values
    print(f"{col}: vals={vals.round(4)}, mean={vals.mean():.4f}, std_ddof1={vals.std(ddof=1):.4f}")
