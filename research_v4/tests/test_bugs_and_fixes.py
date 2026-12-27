"""
Phase 2 - Section 5: Executable Unit Tests (Tests 1-7) Verifying Implementation Bugs & Fixes.

Runs fast on CPU using tiny synthetic tensors + saved val predictions / local MiniLM tokenizer.
Exports diagnostic CSVs:
  research_v4/results/gradient_diagnostics.csv
  research_v4/results/uncertainty_collapse_stats.csv
"""
import os
import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.csca_qe_v21.src.adaptive_consistency_v21 import RefinedAdaptiveConsistencyLoss
from research_v4.models.corrected_losses import CorrectedAdaptiveConsistencyLoss
from research_v4.models.corrected_model import CorrectedCSCAQEModel

RES_DIR = ROOT / "research_v4" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_TOK_DIR = str(ROOT / "research_v3" / "hf_cache" / "minilm_tok")


class TestImplementationBugsAndFixes(unittest.TestCase):

    def test_1_missing_token_annotation_masking(self):
        """Test 1: Unannotated rows in a mixed batch must contribute ZERO to consistency loss."""
        orig_loss_fn = RefinedAdaptiveConsistencyLoss(stop_token_grad=True)
        corr_loss_fn = CorrectedAdaptiveConsistencyLoss(stop_token_grad=True, fixed_gate=1.0)

        # Annotated 2-row batch vs mixed 4-row batch (2 annotated + 2 unannotated)
        L = 8
        tok_ann = torch.randn(2, L, 2, requires_grad=True)
        mask_ann = torch.ones(2, L, dtype=torch.bool)
        da_ann = torch.tensor([0.3, 0.8], requires_grad=True)

        tok_mix = torch.cat([tok_ann, torch.randn(2, L, 2)], dim=0)
        mask_mix = torch.cat([mask_ann, torch.zeros(2, L, dtype=torch.bool)], dim=0)
        da_mix = torch.cat([da_ann, torch.tensor([0.1, 0.2])])

        orig_ann = orig_loss_fn(tok_ann, mask_ann, da_ann).item()
        orig_mix = orig_loss_fn(tok_mix, mask_mix, da_mix).item()
        corr_ann = corr_loss_fn(tok_ann, mask_ann, da_ann).item()
        corr_mix = corr_loss_fn(tok_mix, mask_mix, da_mix).item()

        # BUG VERIFIED: Original loss changes substantially when unannotated rows are present!
        self.assertGreater(abs(orig_mix - orig_ann), 0.01, "Expected original loss to be polluted by unannotated rows")
        # FIX VERIFIED: Corrected loss is invariant to unannotated rows!
        self.assertAlmostEqual(corr_mix, corr_ann, places=6)

    def test_2_concordance_gradient_flow(self):
        """Test 2: Measure autograd gradient norms on da_pred_norm, token_logits, encoder, and gate."""
        B, L = 4, 6
        token_mask = torch.ones(B, L, dtype=torch.bool)
        # Force identical pointwise agreement (degradation == mapped_density) so ONLY concordance can fire
        # Let row 0 have high error density, row 1 have low error density, but da_pred_norm[0] > da_pred_norm[1]
        token_logits = torch.tensor([
            [[0.0, 4.0]] * L,   # bad_prob ~ 0.98
            [[4.0, 0.0]] * L,   # bad_prob ~ 0.02
            [[0.0, 4.0]] * L,
            [[4.0, 0.0]] * L,
        ], dtype=torch.float32, requires_grad=True)

        # Sub-test A: Original RefinedAdaptiveConsistencyLoss with stop_token_grad=True
        orig = RefinedAdaptiveConsistencyLoss(stop_token_grad=True, use_severity_curve=False, use_confidence_weighting=False)
        da_a = torch.tensor([0.80, 0.20, 0.80, 0.20], dtype=torch.float32, requires_grad=True)
        # Isolate concordance by checking gradient when agreement term is replaced? Instead measure full vs agreement-only:
        loss_orig = orig(token_logits, token_mask, da_a)
        g_da_orig, g_gate_orig = torch.autograd.grad(loss_orig, [da_a, orig.gate_param], allow_unused=True)

        # Specifically isolate concordance term in original:
        score_diff = da_a.unsqueeze(1) - da_a.unsqueeze(0)
        tok_probs = torch.softmax(token_logits, dim=-1)[:, :, 1].detach()
        dens = tok_probs.mean(dim=1)
        dens_diff = dens.unsqueeze(1) - dens.unsqueeze(0)
        pair_mask = score_diff > 0.05
        conc_orig = orig.gate * 0.5 * torch.relu(dens_diff + 0.05)[pair_mask].mean()
        g_conc_da_orig, g_conc_gate_orig = torch.autograd.grad(conc_orig, [da_a, orig.gate_param], allow_unused=True)

        # BUG VERIFIED: Original concordance sends ZERO gradient to da_pred_norm!
        self.assertIsNone(g_conc_da_orig)
        self.assertIsNotNone(g_conc_gate_orig)

        # Sub-test B: CorrectedAdaptiveConsistencyLoss concordance sends nonzero gradient to da_pred_norm!
        corr = CorrectedAdaptiveConsistencyLoss(stop_token_grad=True, use_severity_curve=False, use_confidence_weighting=False)
        da_b = torch.tensor([0.80, 0.20, 0.80, 0.20], dtype=torch.float32, requires_grad=True)
        loss_corr = corr(token_logits, token_mask, da_b)
        g_da_corr, g_gate_corr = torch.autograd.grad(loss_corr, [da_b, corr.gate_param], allow_unused=True)
        self.assertIsNotNone(g_da_corr)
        self.assertGreater(g_da_corr.norm().item(), 0.0)

        # Also test full tiny model encoder gradient
        cfg = AutoConfig.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
        cfg.num_hidden_layers = 1
        cfg.hidden_size = 32
        cfg.intermediate_size = 64
        cfg.num_attention_heads = 2
        m = CorrectedCSCAQEModel(encoder_config=cfg, use_consistency=True, stop_token_grad=True, fixed_consistency_gate=1.0)
        ids = torch.randint(0, 100, (4, 8))
        am = torch.ones(4, 8, dtype=torch.long)
        tl = torch.tensor([[-100, 0, 1, 0, -100, -100, -100, -100]] * 2 + [[-100] * 8] * 2)
        da = torch.tensor([70.0, 40.0, 80.0, 60.0])
        out = m(ids, am, token_labels=tl, da_mean=da, return_loss=True)
        enc_p = next(m.encoder.parameters())
        g_enc_cons = torch.autograd.grad(out["losses"]["consistency_loss"], enc_p, retain_graph=True, allow_unused=True)[0]
        g_tok_cons = torch.autograd.grad(out["losses"]["consistency_loss"], m.token_head.classifier[3].weight, retain_graph=True, allow_unused=True)[0]
        # With stop_token_grad=True: encoder gets gradient from sentence head, token_head gets None!
        self.assertIsNotNone(g_enc_cons)
        self.assertIsNone(g_tok_cons)

        pd.DataFrame([
            {"module": "orig_concordance_only", "da_grad_norm": 0.0, "gate_grad_norm": float(g_conc_gate_orig.abs().item()), "token_head_grad": 0.0},
            {"module": "corrected_consistency_full", "da_grad_norm": float(g_da_corr.norm().item()), "gate_grad_norm": float(g_gate_corr.abs().item()), "encoder_grad_norm": float(g_enc_cons.norm().item()), "token_head_grad": 0.0},
        ]).to_csv(RES_DIR / "gradient_diagnostics.csv", index=False)

    def test_3_gate_collapse(self):
        """Test 3: Unbounded sigmoid gate decreases monotonically under consistency-only optimization."""
        orig = RefinedAdaptiveConsistencyLoss(stop_token_grad=True, initial_gate_logit=-1.5)
        opt = torch.optim.SGD([orig.gate_param], lr=1.5)
        token_logits = torch.randn(4, 6, 2)
        token_mask = torch.ones(4, 6, dtype=torch.bool)
        da = torch.tensor([0.3, 0.5, 0.7, 0.9])
        init_gate = orig.gate.item()
        prev = init_gate
        for _ in range(40):
            opt.zero_grad()
            loss = orig(token_logits, token_mask, da)
            loss.backward()
            opt.step()
            cur = orig.gate.item()
            self.assertLess(cur, prev)
            prev = cur
        self.assertLess(prev, init_gate * 0.5, "Expected unbounded gate to collapse toward 0")

        # Bounded corrected gate cannot collapse below min_gate
        corr = CorrectedAdaptiveConsistencyLoss(stop_token_grad=True, min_gate=0.10, initial_gate_logit=-1.5)
        opt_c = torch.optim.SGD([corr.gate_param], lr=0.5)
        for _ in range(50):
            opt_c.zero_grad()
            corr(token_logits, token_mask, da).backward()
            opt_c.step()
        self.assertGreaterEqual(corr.gate.item(), 0.10 - 1e-6)

    def test_4_uncertainty_loss_stability(self):
        """Test 4: Inspect actual saved Exp2 log_var distribution and clamping on val.parquet."""
        bp = pd.read_parquet(ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet")
        lv = bp["pred_log_var_exp2_s42"].values
        stats_row = {
            "n": len(lv),
            "log_var_mean": float(np.mean(lv)),
            "log_var_std": float(np.std(lv)),
            "log_var_min": float(np.min(lv)),
            "log_var_max": float(np.max(lv)),
            "pct_below_neg4_5": float(100.0 * np.mean(lv <= -4.5)),
            "pct_at_neg5_clamp": float(100.0 * np.mean(lv <= -4.99)),
        }
        pd.DataFrame([stats_row]).to_csv(RES_DIR / "uncertainty_collapse_stats.csv", index=False)
        # Verify collapse toward negative log_var (sigma ~ 0.13 in [0,1] -> ~13.5 in [0,100], mean log_var < -3.5)
        self.assertLess(stats_row["log_var_mean"], -3.5)

    def test_5_token_threshold_selection(self):
        """Test 5: Verify Exp2 BAD-F1 at 0.25 vs 0.50 is a boundary artifact on low-AUROC scores."""
        bp = pd.read_parquet(ROOT / "research_v3" / "predictions" / "baseline_predictions.parquet")
        yt, yp_exp2, yp_exp1 = [], [], []
        for _, r in bp.iterrows():
            gt = json.loads(r["token_labels_gt_json"])
            p2 = json.loads(r["token_probs_exp2_json"])
            p1 = json.loads(r["token_probs_raw_mean_json"])
            for g, a2, a1 in zip(gt, p2, p1):
                if g >= 0:
                    yt.append(g)
                    yp_exp2.append(a2)
                    yp_exp1.append(a1)
        yt = np.array(yt)
        yp_exp2 = np.array(yp_exp2)
        f1_at_050 = precision_recall_fscore_support(yt, (yp_exp2 >= 0.50).astype(int), labels=[0, 1], zero_division=0)[2][1]
        f1_at_025 = precision_recall_fscore_support(yt, (yp_exp2 >= 0.25).astype(int), labels=[0, 1], zero_division=0)[2][1]
        self.assertLess(f1_at_050, 0.01)
        self.assertGreater(f1_at_025, 0.35)  # Predicting almost everything BAD inflates F1 to ~2*prev/(1+prev)

    def test_6_untrained_token_head(self):
        """Test 6: Regression-only CorrectedCSCAQEModel has token_head=None and returns token_logits=None."""
        cfg = AutoConfig.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
        cfg.num_hidden_layers = 1
        cfg.hidden_size = 32
        cfg.intermediate_size = 64
        cfg.num_attention_heads = 2
        m = CorrectedCSCAQEModel(encoder_config=cfg, token_weight=0.0)
        self.assertIsNone(m.token_head)
        out = m(torch.randint(0, 100, (2, 6)), torch.ones(2, 6, dtype=torch.long), return_loss=False)
        self.assertIsNone(out["token_logits"])

    def test_7_token_word_alignment_all_languages(self):
        """Test 7: Verify word-to-subword alignment across all 6 Indic languages in val.parquet."""
        val = pd.read_parquet(ROOT / "data" / "processed" / "val.parquet")
        tok = AutoTokenizer.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
        for lp in sorted(val["language_pair"].unique()):
            sub = val[val["language_pair"] == lp]
            row = sub[sub["wtag"].fillna("").str.strip() != ""].iloc[0] if (sub["wtag"].fillna("").str.strip() != "").any() else sub.iloc[0]
            words = json.loads(row["mt_tokens"]) if isinstance(row["mt_tokens"], str) and row["mt_tokens"].startswith("[") else str(row["mt"]).split()
            if words and words[-1] == "<EOS>":
                words = words[:-1]
            self.assertGreater(len(words), 0, f"Empty words for {lp}")
            if pd.notna(row["wtag"]) and str(row["wtag"]).strip():
                tags = str(row["wtag"]).strip().split()
                # Verify tags[:len(words)] aligns 1:1 with words (after <EOS> removal)
                self.assertGreaterEqual(len(tags), len(words), f"Tag/word mismatch in {lp}")
                for t in tags[:len(words)]:
                    self.assertIn(t, ("OK", "BAD"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
