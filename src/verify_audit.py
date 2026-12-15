import json
d = json.load(open("research/statistical_audit.json"))
print(f"Bootstrap resamples: {d['n_bootstraps']:,}")
print(f"Bonferroni threshold: {d['multiple_testing_correction']['bonferroni_threshold']:.4f}")
print()
for k, v in d["pairwise_comparisons"].items():
    print(f"E5 vs {k}:")
    print(f"  Delta r = +{v['delta_r']:.4f}  95%CI=[{v['ci_95_delta_r'][0]:.4f},{v['ci_95_delta_r'][1]:.4f}]  p={v['empirical_p_value_r']}")
    print(f"  Delta rho = +{v['delta_rho']:.4f}  95%CI=[{v['ci_95_delta_rho'][0]:.4f},{v['ci_95_delta_rho'][1]:.4f}]  p={v['empirical_p_value_rho']}")
    print(f"  Cohen's d = {v['error_reduction_cohens_d']:.4f}  |  Sig after Holm-Bonferroni: {v['statistically_significant_after_correction']}")
    print()
