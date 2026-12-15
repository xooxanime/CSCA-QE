import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

class COMETKiwiEvaluator(nn.Module):
    def __init__(self, checkpoint_path, infoxlm_path="microsoft/infoxlm-large"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(infoxlm_path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(infoxlm_path, local_files_only=True)
        
        # Load weights from checkpoint
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        sd = ckpt["state_dict"]
        
        # 1. Load encoder weights
        enc_sd = {k[len("encoder.model."):]: v for k, v in sd.items() if k.startswith("encoder.model.")}
        missing, unexpected = self.encoder.load_state_dict(enc_sd, strict=False)
        print(f"Loaded encoder from COMETKiwi ckpt: {len(enc_sd)} keys (missing: {len(missing)}, unexpected: {len(unexpected)})")
        
        # 2. Layerwise attention weights (25 layers: embeddings + 24 layers)
        self.scalar_params = nn.Parameter(torch.zeros(25))
        for i in range(25):
            k = f"layerwise_attention.scalar_parameters.{i}"
            if k in sd:
                self.scalar_params.data[i] = sd[k].squeeze()
        self.gamma = nn.Parameter(sd.get("layerwise_attention.gamma", torch.ones(1)).squeeze())
        
        # 3. Estimator Feed-Forward: Linear(1024, 3072) -> Tanh -> Linear(3072, 1024) -> Tanh -> Linear(1024, 1)
        self.ff0 = nn.Linear(1024, 3072)
        self.ff0.weight.data.copy_(sd["estimator.ff.0.weight"])
        self.ff0.bias.data.copy_(sd["estimator.ff.0.bias"])
        
        self.ff3 = nn.Linear(3072, 1024)
        self.ff3.weight.data.copy_(sd["estimator.ff.3.weight"])
        self.ff3.bias.data.copy_(sd["estimator.ff.3.bias"])
        
        self.ff6 = nn.Linear(1024, 1)
        self.ff6.weight.data.copy_(sd["estimator.ff.6.weight"])
        self.ff6.bias.data.copy_(sd["estimator.ff.6.bias"])
        
    def forward(self, mt_texts, src_texts):
        # COMETKiwi tokenizes mt first, then src: <s> mt </s></s> src </s>
        inputs = self.tokenizer(
            text=mt_texts,
            text_pair=src_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # Get all hidden states
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        all_hidden_states = outputs.hidden_states # tuple of 25 tensors [B, L, 1024]
        
        # Scalar mix across 25 layers: softmax(scalar_params)
        weights = F.softmax(self.scalar_params, dim=0)
        # Stack: [25, B, L, 1024]
        stacked = torch.stack(all_hidden_states, dim=0)
        # Weighted sum: [B, L, 1024]
        mixed = (weights.view(25, 1, 1, 1) * stacked).sum(dim=0) * self.gamma
        
        # Average pooling over non-padding tokens
        mask = attention_mask.unsqueeze(-1).float() # [B, L, 1]
        pooled = (mixed * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9) # [B, 1024]
        
        # Estimator
        h = torch.tanh(self.ff0(pooled))
        h = torch.tanh(self.ff3(h))
        score = self.ff6(h).squeeze(-1) # [B]
        return score

if __name__ == "__main__":
    ckpt_path = os.path.expanduser("~/.cache/huggingface/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/1ad785194e391eebc6c53e2d0776cada8f83179a/checkpoints/model.ckpt")
    model = COMETKiwiEvaluator(ckpt_path)
    model.eval()
    with torch.no_grad():
        score = model(["यह एक परीक्षण अनुवाद है।"], ["This is a test translation."])
        print("COMETKiwi predicted score:", score.item())
