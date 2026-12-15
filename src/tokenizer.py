"""Tokenizer and subword-to-word label alignment for Multilingual QE."""
import os
import json
import torch
from transformers import AutoTokenizer

# Enable offline loading from local cache if network is unavailable
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

LANG_TO_ID = {
    "en-hi": 0, "en-mr": 1, "en-ta": 2, "en-gu": 3, "en-te": 4, "en-ml": 5,
    "et-en": 6, "ne-en": 7, "si-en": 8, "unknown": 9
}

class QETokenizer:
    """
    Handles joint source-MT tokenization and subword alignment
    for token-level error tags (OK/BAD).
    """
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_length: int = 256):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length

    def encode_pair(self, source: str, mt: str, wtags_str: str = None, mt_tokens=None, language_pair: str = "en-hi"):
        """
        Tokenizes: <s> source </s></s> mt </s> (or [CLS] source [SEP] mt [SEP])
        Aligns word-level OK/BAD tags to mt subwords.
        
        Returns:
            input_ids: list of int
            attention_mask: list of int
            token_labels: list of int (0 for OK, 1 for BAD, -100 for ignored/source/special)
            lang_id: int
        """
        source = str(source).strip() if source is not None else ""
        mt = str(mt).strip() if mt is not None else ""

        # Tokenize source
        src_enc = self.tokenizer(source, add_special_tokens=False)
        src_ids = src_enc["input_ids"]

        # Parse word-level tags if available
        tags = []
        if wtags_str and str(wtags_str).strip() not in ["", "nan", "None"]:
            tags = str(wtags_str).strip().split()

        # Parse mt tokens or split by whitespace
        words = []
        if mt_tokens is not None and str(mt_tokens) not in ["nan", "None", ""]:
            try:
                if isinstance(mt_tokens, str) and mt_tokens.startswith("["):
                    words = json.loads(mt_tokens)
                elif isinstance(mt_tokens, (list, tuple)):
                    words = list(mt_tokens)
            except Exception:
                words = mt.split()
        if not words:
            words = mt.split()

        # Remove trailing <EOS> if present in words
        if words and words[-1] == "<EOS>":
            words = words[:-1]
            if len(tags) > len(words):
                tags = tags[:len(words)]

        # Tokenize each MT word and assign labels
        mt_subword_ids = []
        mt_subword_labels = []

        has_tags = (len(tags) == len(words) and len(words) > 0)

        for w_idx, word in enumerate(words):
            subwords = self.tokenizer.tokenize(" " + word if w_idx > 0 or not word.startswith(" ") else word)
            sub_ids = self.tokenizer.convert_tokens_to_ids(subwords)
            if not sub_ids:
                sub_ids = [self.tokenizer.unk_token_id]
            
            mt_subword_ids.extend(sub_ids)
            label = -100
            if has_tags:
                tag = tags[w_idx]
                label = 1 if tag == "BAD" else 0
            
            # Assign label to all subwords of this word
            mt_subword_labels.extend([label] * len(sub_ids))

        # If no MT words were processed, tokenize the raw string
        if not mt_subword_ids and mt:
            mt_enc = self.tokenizer(mt, add_special_tokens=False)
            mt_subword_ids = mt_enc["input_ids"]
            mt_subword_labels = [-100] * len(mt_subword_ids)

        # Assemble full sequence:
        # [CLS] / <s>, source_ids, [SEP] / </s>, mt_ids, [SEP] / </s>
        bos_id = self.tokenizer.cls_token_id or self.tokenizer.bos_token_id
        eos_id = self.tokenizer.sep_token_id or self.tokenizer.eos_token_id

        # Reserve space for special tokens (3 special tokens: BOS, SEP, SEP)
        avail = self.max_length - 3
        if len(src_ids) + len(mt_subword_ids) > avail:
            # Allocate space proportionally
            max_src = max(10, avail // 2)
            max_mt = avail - max_src
            if len(src_ids) > max_src:
                src_ids = src_ids[:max_src]
            if len(mt_subword_ids) > (avail - len(src_ids)):
                mt_subword_ids = mt_subword_ids[:(avail - len(src_ids))]
                mt_subword_labels = mt_subword_labels[:len(mt_subword_ids)]

        input_ids = [bos_id] + src_ids + [eos_id] + mt_subword_ids + [eos_id]
        attention_mask = [1] * len(input_ids)
        token_labels = [-100] + ([-100] * len(src_ids)) + [-100] + mt_subword_labels + [-100]

        lang_id = LANG_TO_ID.get(language_pair, LANG_TO_ID["unknown"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_labels": token_labels,
            "lang_id": lang_id
        }
