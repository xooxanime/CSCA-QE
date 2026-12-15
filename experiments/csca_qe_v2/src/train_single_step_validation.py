"""
Single-step smoke validation for all CSCA-QE v2 configurations.
Verifies that E6, E7, E8, E9, E10 and all ablations execute cleanly without errors.
"""
import sys
import torch
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v2.src.model_v2 import CSCAQEV2Model
from experiments.csca_qe_v2.src.train_v2 import EXPERIMENT_CONFIGS
from experiments.csca_qe_v2.src.pcgrad import project_conflicting_gradients

def test_all_configs():
    print("Testing all CSCA-QE v2 configurations on synthetic mini-batch...")
    B, L = 4, 16
    input_ids = torch.randint(0, 1000, (B, L))
    attention_mask = torch.ones(B, L, dtype=torch.long)
    token_labels = torch.randint(-1, 2, (B, L))
    token_labels[token_labels == -1] = -100
    da_mean = torch.tensor([75.0, 42.0, 88.0, 50.0])
    lps = ["en-hi", "en-hi", "en-ta", "en-ta"]

    for exp_id, cfg in EXPERIMENT_CONFIGS.items():
        print(f"Checking configuration: {exp_id} ...", end=" ")
        model = CSCAQEV2Model(
            backbone_name="FacebookAI/xlm-roberta-base",
            use_adaptive_consistency=cfg["use_adaptive_consistency"],
            use_improved_ranking=cfg["use_improved_ranking"],
            use_token_focal_loss=cfg["use_token_focal_loss"],
            use_uncertainty=cfg["use_uncertainty"],
            stop_token_grad_in_consistency=cfg["stop_token_grad_in_consistency"],
            token_weight=cfg["token_weight"],
            consistency_weight=cfg["consistency_weight"],
            ranking_weight=cfg["ranking_weight"]
        )
        model.train()

        res = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_labels=token_labels,
            da_mean=da_mean,
            language_pairs=lps,
            return_loss=True
        )
        losses = res["losses"]
        
        if cfg["use_pcgrad"]:
            task_losses = [
                losses["regression_loss"],
                losses["token_loss"] * cfg["token_weight"],
                losses["ranking_loss"] * cfg["ranking_weight"]
            ]
            project_conflicting_gradients(task_losses, list(model.parameters()))
        else:
            losses["total_loss"].backward()

        print("[OK]")

    print("\nAll 8 configurations passed single-step validation successfully!")

if __name__ == "__main__":
    test_all_configs()
