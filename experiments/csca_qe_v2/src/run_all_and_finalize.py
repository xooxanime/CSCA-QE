"""
Master Pipeline Runner for CSCA-QE v2.

Sequentially executes:
1. Experimental Suite (E6 through E10 + 3 Ablations)
2. Statistical Significance Suite (B=10,000 Paired Stratified Bootstrap)
3. Research Publication Figure Generation
"""
import os
import sys
import time
from pathlib import Path

# Add project root
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v2.src.run_v2_suite import run_suite
from experiments.csca_qe_v2.src.significance_v2 import run_v2_significance_audit
from experiments.csca_qe_v2.src.generate_v2_figures import generate_v2_figures

def main():
    start_total = time.time()
    print("==================================================================")
    print("Starting CSCA-QE v2 End-to-End Execution Pipeline")
    print(f"Timestamp: {time.ctime()}")
    print("==================================================================\n")

    # Step 1: Run suite (skips completed experiments like E6)
    print(">>> STEP 1: Running Model Training & Evaluation Suite <<<")
    run_suite(
        backbone="FacebookAI/xlm-roberta-base",
        epochs=3,
        batch_size=16,
        lr=2e-5
    )

    # Step 2: Statistical Significance
    print("\n>>> STEP 2: Running B=10,000 Paired Bootstrap Significance Audit <<<")
    try:
        run_v2_significance_audit(n_bootstraps=10000, seed=42)
    except Exception as e:
        print(f"Significance audit warning/error: {e}")

    # Step 3: Figure Generation
    print("\n>>> STEP 3: Generating Publication Figures <<<")
    try:
        generate_v2_figures()
    except Exception as e:
        print(f"Figure generation warning/error: {e}")

    elapsed_total = round((time.time() - start_total) / 60, 2)
    print("\n==================================================================")
    print(f"CSCA-QE v2 Pipeline Fully Completed in {elapsed_total} minutes!")
    print("==================================================================")

if __name__ == "__main__":
    main()
