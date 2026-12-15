"""PyTorch Dataset and Dynamic Batching Collator for Indic QE."""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class QEDataset(Dataset):
    """
    Dataset storing pre-encoded or on-the-fly encoded QE instances.
    """
    def __init__(self, df: pd.DataFrame, qe_tokenizer, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.qe_tokenizer = qe_tokenizer
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        source = row.get("source", "")
        mt = row.get("mt", "")
        wtag = row.get("wtag", None)
        mt_tokens = row.get("mt_tokens", None)
        lp = row.get("language_pair", "en-hi")

        enc = self.qe_tokenizer.encode_pair(
            source=source,
            mt=mt,
            wtags_str=wtag,
            mt_tokens=mt_tokens,
            language_pair=lp
        )

        da_mean = float(row["da_mean"]) if ("da_mean" in row and pd.notna(row["da_mean"])) else float("nan")
        da_std = float(row["da_std"]) if ("da_std" in row and pd.notna(row["da_std"])) else 0.0

        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "token_labels": enc["token_labels"],
            "da_mean": da_mean,
            "da_std": da_std,
            "lang_id": enc["lang_id"],
            "language_pair": lp,
            "uid": row.get("uid", str(idx))
        }

        # Keep difficulty flags if present for stratified evaluation
        for ax in ["axis_a1", "axis_a2", "axis_a3", "axis_a4"]:
            if ax in row and pd.notna(row[ax]):
                item[ax] = bool(row[ax])

        return item

class QECollator:
    """
    Dynamic padding collator for variable-length batches.
    Pads input_ids with pad_token_id, attention_mask with 0, and token_labels with -100.
    """
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list):
        max_len = max(len(x["input_ids"]) for x in batch)

        batch_input_ids = []
        batch_attention_mask = []
        batch_token_labels = []
        batch_da = []
        batch_da_std = []
        batch_lang_id = []
        batch_lps = []
        batch_uids = []

        for x in batch:
            cur_len = len(x["input_ids"])
            pad_len = max_len - cur_len

            batch_input_ids.append(x["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(x["attention_mask"] + [0] * pad_len)
            batch_token_labels.append(x["token_labels"] + [-100] * pad_len)
            batch_da.append(x["da_mean"])
            batch_da_std.append(x["da_std"])
            batch_lang_id.append(x["lang_id"])
            batch_lps.append(x["language_pair"])
            batch_uids.append(x["uid"])

        res = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "token_labels": torch.tensor(batch_token_labels, dtype=torch.long),
            "da_mean": torch.tensor(batch_da, dtype=torch.float32),
            "da_std": torch.tensor(batch_da_std, dtype=torch.float32),
            "lang_id": torch.tensor(batch_lang_id, dtype=torch.long),
            "language_pair": batch_lps,
            "uid": batch_uids
        }

        # Add difficulty axes if present in first element
        for ax in ["axis_a1", "axis_a2", "axis_a3", "axis_a4"]:
            if ax in batch[0]:
                res[ax] = [x.get(ax, False) for x in batch]

        return res

