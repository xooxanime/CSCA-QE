"""Main entry point for Indic-QE Research Project."""
import argparse
import sys
import os

from src.train import train_experiment
from src.preprocessing import preprocess_and_save

EXPERIMENTS = [
    "configs/baseline.yaml",      # E1: Regression only
    "configs/multitask.yaml",     # E2: Regression + Token head
    "configs/consistency.yaml",   # E3: + Cross-signal consistency
    "configs/ranking.yaml",       # E4: + Language-balanced ranking
    "configs/full_model.yaml",    # E5: + Uncertainty estimation
]

def main():
    parser = argparse.ArgumentParser(description="Multilingual Indic QE Research Runner")
    parser.add_argument("--prepare-data", action="store_true", help="Run dataset preprocessing")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--run-all", action="store_true", help="Run all controlled experiments E1 to E5 sequentially")
    
    args = parser.parse_args()

    if args.prepare_data:
        preprocess_and_save()

    if args.config:
        print(f"Executing experiment with config: {args.config}")
        train_experiment(args.config)

    elif args.run_all:
        print("Executing full experimental suite (E1 to E5)...")
        for exp_cfg in EXPERIMENTS:
            print(f"\n>>>>>>>>>>>>>>> Running {exp_cfg} <<<<<<<<<<<<<<<")
            train_experiment(exp_cfg)

    elif not args.prepare_data:
        parser.print_help()

if __name__ == "__main__":
    main()

