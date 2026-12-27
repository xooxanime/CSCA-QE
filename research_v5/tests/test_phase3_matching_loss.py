"""
Phase 3 - Section 7: Unit Tests & Gradient Sanity Checks for T0-T6 & CrossedPairMatchingLoss.
"""
import sys
import unittest
from pathlib import Path
import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_v4.models.corrected_model import CorrectedCSCAQEModel
from research_v5.models.training_variants import CrossedPairMatchingLoss, TRAINING_VARIANTS_T0_T6

LOCAL_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")


class TestPhase3MatchingLoss(unittest.TestCase):

    def test_crossed_pair_cancellation_and_per_pair_control(self):
        """Verify D can hide failure on one pair, while per_pair_control catches it."""
        loss_d = CrossedPairMatchingLoss(margin=0.10, per_pair_control=False)
        loss_ctrl = CrossedPairMatchingLoss(margin=0.10, per_pair_control=True)

        # Pair 1 succeeds strongly (0.8 - 0.2 = +0.60), Pair 2 fails (0.4 - 0.8 = -0.40) -> D = +0.20 > 0.10
        q11 = torch.tensor([0.80], requires_grad=True)
        q12 = torch.tensor([0.20], requires_grad=True)
        q22 = torch.tensor([0.40], requires_grad=True)
        q21 = torch.tensor([0.80], requires_grad=True)

        self.assertAlmostEqual(loss_d(q11, q22, q12, q21).item(), 0.0, places=6)
        self.assertGreater(loss_ctrl(q11, q22, q12, q21).item(), 0.10)

    def test_forward_backward_sanity_tiny_model(self):
        """Small forward/backward sanity check combining L_reg + L_tok + L_match."""
        cfg = AutoConfig.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
        cfg.num_hidden_layers = 1
        cfg.hidden_size = 32
        cfg.intermediate_size = 64
        cfg.num_attention_heads = 2
        model = CorrectedCSCAQEModel(encoder_config=cfg, use_consistency=False)
        match_fn = CrossedPairMatchingLoss(margin=0.10)

        ids1 = torch.randint(0, 100, (2, 8))
        am1 = torch.ones(2, 8, dtype=torch.long)
        tl = torch.tensor([[-100, 0, 1, 0, -100, -100, -100, -100], [-100] * 8])
        da = torch.tensor([80.0, 50.0])

        out_pos = model(ids1, am1, token_labels=tl, da_mean=da, return_loss=True)
        ids_cross = torch.randint(0, 100, (2, 8))
        out_cross = model(ids_cross, am1, return_loss=False)

        q11, q22 = out_pos["score_norm"][0:1], out_pos["score_norm"][1:2]
        q12, q21 = out_cross["score_norm"][0:1], out_cross["score_norm"][1:2]
        l_match = match_fn(q11, q22, q12, q21)
        l_tot = out_pos["losses"]["total_loss"] + 2.0 * l_match
        l_tot.backward()

        enc_grad = next(model.encoder.parameters()).grad
        self.assertIsNotNone(enc_grad)
        self.assertGreater(enc_grad.norm().item(), 0.0)
        self.assertEqual(len(TRAINING_VARIANTS_T0_T6), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
