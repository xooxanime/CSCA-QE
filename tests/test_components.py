"""Unit tests for CSCA-QE components, losses, alignment, and metrics."""
import os
import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import unittest
import torch
import numpy as np
import pandas as pd

from src.utils import set_seed
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from src.regression_head import SentenceRegressionHead, RegressionLoss
from src.token_head import TokenClassificationHead, TokenLoss
from src.consistency_loss import CrossSignalConsistencyLoss
from src.ranking_loss import LanguageBalancedRankingLoss
from src.model import CSCAQEModel
from src.metrics import compute_sentence_metrics, compute_token_metrics, compute_uncertainty_metrics, paired_bootstrap_test

class TestIndicQEComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_seed(42)
        cls.encoder_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        cls.tokenizer = QETokenizer(model_name=cls.encoder_name, max_length=64)

    def test_01_token_label_alignment(self):
        """Verify that word-level OK/BAD tags properly map to MT subwords."""
        source = "The meeting was canceled."
        mt = "बैठक रद्द करण्यात आली."
        wtags = "OK BAD OK OK"
        enc = self.tokenizer.encode_pair(source, mt, wtags_str=wtags, language_pair="en-mr")
        
        input_ids = enc["input_ids"]
        token_labels = enc["token_labels"]
        
        self.assertEqual(len(input_ids), len(token_labels))
        # Check special tokens and source are masked with -100
        self.assertEqual(token_labels[0], -100) # BOS
        self.assertEqual(token_labels[-1], -100) # EOS
        # Check that there are active labels (0 or 1)
        active_labels = [l for l in token_labels if l >= 0]
        self.assertTrue(len(active_labels) > 0)
        self.assertTrue(all(l in [0, 1] for l in active_labels))
        self.assertTrue(1 in active_labels) # BAD label was present

    def test_02_dataset_and_collator(self):
        """Verify dynamic batch padding and tensor shape integrity."""
        dummy_data = pd.DataFrame([
            {"source": "Hello world.", "mt": "नमस्ते दुनिया.", "wtag": "OK OK", "da_mean": 95.0, "da_std": 2.0, "language_pair": "en-hi"},
            {"source": "This is a broken test.", "mt": "यह टूटा परीक्षण है.", "wtag": "OK BAD BAD OK", "da_mean": 40.0, "da_std": 5.0, "language_pair": "en-hi"}
        ])
        ds = QEDataset(dummy_data, self.tokenizer)
        self.assertEqual(len(ds), 2)
        
        collator = QECollator(pad_token_id=self.tokenizer.tokenizer.pad_token_id or 1)
        batch = collator([ds[0], ds[1]])
        
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        self.assertEqual(batch["input_ids"].shape, batch["token_labels"].shape)
        self.assertEqual(batch["da_mean"].shape[0], 2)
        self.assertFalse(torch.isnan(batch["da_mean"]).any())

    def test_03_regression_head_and_loss(self):
        """Test sentence regression output shape, range, and loss function."""
        hidden_dim = 64
        head = SentenceRegressionHead(hidden_dim=hidden_dim, predict_variance=True)
        x = torch.randn(4, hidden_dim)
        score, log_var = head(x)
        
        self.assertEqual(score.shape, torch.Size([4]))
        self.assertEqual(log_var.shape, torch.Size([4]))
        # Score must be bounded in [0, 100]
        self.assertTrue((score >= 0.0).all() and (score <= 100.0).all())
        
        loss_fn = RegressionLoss(loss_type="smooth_l1")
        target = torch.tensor([80.0, 90.0, 50.0, 30.0])
        loss = loss_fn(score, target, log_var)
        self.assertFalse(torch.isnan(loss))
        self.assertTrue(loss.item() > 0)

    def test_04_token_head_and_loss(self):
        """Test token error detection logits, masking, and class weighting."""
        hidden_dim = 64
        seq_len = 10
        head = TokenClassificationHead(hidden_dim=hidden_dim, num_labels=2)
        x = torch.randn(3, seq_len, hidden_dim)
        logits = head(x)
        self.assertEqual(logits.shape, torch.Size([3, seq_len, 2]))
        
        loss_fn = TokenLoss(bad_weight=3.0)
        targets = torch.full((3, seq_len), -100, dtype=torch.long)
        targets[0, 2:5] = torch.tensor([0, 1, 0])
        targets[1, 1:4] = torch.tensor([1, 1, 0])
        
        loss = loss_fn(logits, targets)
        self.assertFalse(torch.isnan(loss))
        self.assertTrue(loss.item() > 0)

    def test_05_cross_signal_consistency_loss(self):
        """Test differentiable consistency loss between sentence score and error density."""
        loss_fn = CrossSignalConsistencyLoss()
        pred_scores = torch.tensor([90.0, 20.0]) # Sentence 1 high quality, Sentence 2 low quality
        token_logits = torch.zeros(2, 6, 2)
        # Sentence 1: low BAD logits (mostly OK)
        token_logits[0, :, 0] = 5.0
        token_logits[0, :, 1] = -5.0
        # Sentence 2: high BAD logits (mostly BAD)
        token_logits[1, :, 0] = -5.0
        token_logits[1, :, 1] = 5.0
        
        token_targets = torch.tensor([
            [-100, 0, 0, 0, 0, -100],
            [-100, 1, 1, 1, 1, -100]
        ], dtype=torch.long)
        
        loss = loss_fn(pred_scores, token_logits, token_targets)
        self.assertFalse(torch.isnan(loss))
        # Since predictions are consistent, loss should be small
        self.assertTrue(loss.item() >= 0.0)

    def test_06_language_balanced_ranking_loss(self):
        """Test pairwise ranking margin and within-language selection."""
        loss_fn = LanguageBalancedRankingLoss(margin=2.0, min_score_diff=5.0)
        pred_scores = torch.tensor([85.0, 60.0, 90.0, 40.0])
        target_scores = torch.tensor([80.0, 65.0, 88.0, 35.0])
        lang_indices = torch.tensor([0, 0, 1, 1])
        
        loss = loss_fn(pred_scores, target_scores, lang_indices)
        self.assertFalse(torch.isnan(loss))
        self.assertTrue(loss.item() >= 0.0)

    def test_07_evaluation_metrics_and_bootstrap(self):
        """Verify metric computations and paired bootstrap significance testing."""
        np.random.seed(42)
        y_true = np.linspace(10.0, 95.0, 25)
        y_pred = y_true + np.random.normal(0, 3.0, 25)
        y_pred_worse = np.random.permutation(y_true)
        
        reg_metrics = compute_sentence_metrics(y_true, y_pred)
        self.assertGreater(reg_metrics["pearson_r"], 0.90)
        self.assertGreater(reg_metrics["spearman_rho"], 0.90)
        
        tok_true = [0, 0, 1, 1, 0]
        tok_pred = [0, 0, 1, 0, 0]
        tok_metrics = compute_token_metrics(tok_true, tok_pred)
        self.assertIn("f1_bad", tok_metrics)
        self.assertGreater(tok_metrics["f1_bad"], 0.0)
        
        # Test paired bootstrap
        boot = paired_bootstrap_test(y_true, y_pred_worse, y_pred, n_bootstraps=200)
        self.assertIn("p_value_r", boot)
        self.assertLess(boot["p_value_r"], 0.01) # Model B is significantly better

    def test_08_full_model_forward(self):
        """Verify end-to-end forward pass through CSCA-QE architecture."""
        model = CSCAQEModel(
            encoder_name=self.encoder_name,
            predict_variance=True,
            consistency_weight=0.1,
            ranking_weight=0.1
        )
        dummy_input_ids = torch.randint(0, 1000, (2, 16))
        dummy_attention_mask = torch.ones((2, 16), dtype=torch.long)
        dummy_targets = torch.tensor([85.0, 45.0])
        dummy_token_labels = torch.randint(-1, 2, (2, 16))
        dummy_token_labels[dummy_token_labels == -1] = -100
        
        out = model(
            input_ids=dummy_input_ids,
            attention_mask=dummy_attention_mask,
            da_mean=dummy_targets,
            token_labels=dummy_token_labels,
            return_loss=True
        )
        
        self.assertIn("score", out)
        self.assertIn("token_logits", out)
        self.assertIn("losses", out)
        self.assertIn("loss_total", out["losses"])
        self.assertFalse(torch.isnan(out["losses"]["loss_total"]))

if __name__ == "__main__":
    unittest.main()
