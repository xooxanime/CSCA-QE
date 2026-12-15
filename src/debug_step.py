"""Debug step execution to test training step 1 and diagnose any crash."""
import os
import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
import pandas as pd
from torch.utils.data import DataLoader

from src.utils import set_seed, get_device
from src.tokenizer import QETokenizer
from src.dataset import QEDataset, QECollator
from src.model import CSCAQEModel

def test_step():
    print("Testing step 1...")
    device = get_device()
    print("Device:", device)
    
    tokenizer = QETokenizer(max_length=64)
    data_dir = os.path.join("data", "processed")
    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet")).iloc[:32]
    
    dataset = QEDataset(train_df, tokenizer, is_train=True)
    collator = QECollator(pad_token_id=tokenizer.tokenizer.pad_token_id or 1)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collator)
    
    model = CSCAQEModel(
        encoder_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dropout=0.1,
        predict_variance=True,
        consistency_weight=0.1,
        ranking_weight=0.1,
        token_weight=1.0,
        regression_weight=1.0
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    
    for step, batch in enumerate(loader):
        print(f"Step {step}...")
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_labels = batch["token_labels"].to(device)
        da_mean = batch["da_mean"].to(device)
        lang_id = batch["lang_id"].to(device)
        
        print("Calling forward...")
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_labels=token_labels,
            da_mean=da_mean,
            lang_id=lang_id,
            return_loss=True
        )
        print("Losses:", {k: round(v.item(), 4) for k, v in out["losses"].items()})
        print("Calling backward...")
        out["losses"]["loss_total"].backward()
        print("Calling optimizer.step()...")
        optimizer.step()
        optimizer.zero_grad()
        print("Step completed successfully!")
        break
    print("ALL TESTS PASSED!")

if __name__ == "__main__":
    test_step()

