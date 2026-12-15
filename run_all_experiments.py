"""
Master experiment runner: executes E1–E5 sequentially, records all results.
Run from the project root:  python run_all_experiments.py
"""
import os
import sys
import json
import time
import traceback
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.train import train_experiment

CONFIGS = [
    ("E1 — Regression Baseline",          "configs/baseline.yaml"),
    ("E2 — Multitask (Reg + Token)",       "configs/multitask.yaml"),
    ("E3 — +Consistency Loss",             "configs/consistency.yaml"),
    ("E4 — +Ranking Loss",                 "configs/ranking.yaml"),
    ("E5 — Full CSCA-QE (+Uncertainty)",   "configs/full_model.yaml"),
]

summary_path = os.path.join("results", "experiment_summary.json")
os.makedirs("results", exist_ok=True)

results_all = {}
wall_start = time.time()

for label, cfg_path in CONFIGS:
    print(f"\n{'='*70}")
    print(f"  RUNNING: {label}")
    print(f"  Config : {cfg_path}")
    print(f"{'='*70}\n")
    exp_start = time.time()
    try:
        metrics = train_experiment(cfg_path)
        elapsed = time.time() - exp_start
        print(f"\n[OK] {label} completed in {elapsed/60:.1f} min")
        print(f"     Pearson r       : {metrics['overall_sentence']['pearson_r']:.4f}")
        print(f"     Spearman rho    : {metrics['overall_sentence']['spearman_rho']:.4f}")
        print(f"     Cross-lingual r : {metrics['overall_sentence']['cross_lingual_r']:.4f}")
        print(f"     Macro Pearson   : {metrics['overall_sentence']['macro_pearson_r']:.4f}")
        print(f"     BAD-F1          : {metrics['overall_token']['f1_bad']:.4f}")
        results_all[label] = {
            "config": cfg_path,
            "elapsed_min": round(elapsed / 60, 2),
            "metrics": metrics,
            "status": "OK"
        }
    except Exception as e:
        elapsed = time.time() - exp_start
        tb = traceback.format_exc()
        print(f"\n[ERROR] {label} FAILED after {elapsed/60:.1f} min")
        print(tb)
        results_all[label] = {
            "config": cfg_path,
            "elapsed_min": round(elapsed / 60, 2),
            "error": str(e),
            "traceback": tb,
            "status": "ERROR"
        }

    # Save intermediate summary after each run
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_all, f, indent=2, default=str)

total_time = time.time() - wall_start
print(f"\n{'='*70}")
print(f"ALL EXPERIMENTS COMPLETE — Total wall time: {total_time/60:.1f} min")
print(f"Results saved to: {summary_path}")
print(f"{'='*70}\n")

# Print final summary table
print(f"{'Experiment':<45} {'Pearson':>8} {'Spearman':>9} {'CrossLing':>10} {'BAD-F1':>7} {'Status'}")
print("-"*90)
for label, res in results_all.items():
    if res["status"] == "OK":
        m = res["metrics"]["overall_sentence"]
        t = res["metrics"]["overall_token"]
        print(f"{label:<45} {m['pearson_r']:>8.4f} {m['spearman_rho']:>9.4f} {m['cross_lingual_r']:>10.4f} {t['f1_bad']:>7.4f}  OK")
    else:
        print(f"{label:<45} {'—':>8} {'—':>9} {'—':>10} {'—':>7}  ERROR: {res['error'][:40]}")

