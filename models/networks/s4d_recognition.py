import torch
import torch.nn as nn
import torch.nn.functional as F
from models.s4.s4d import S4D

class NeuromorphicAudioS4D(nn.Module):
    def __init__(self, num_channels=32, d_model=128, num_classes=11, n_layers=4, d_state=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.channel_emb = nn.Embedding(num_channels * 2, d_model // 2)
        self.polarity_emb = nn.Embedding(2, d_model // 2)
        
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                's4d': S4D(d_model=d_model, d_state=d_state, dropout=dropout),
                'norm': nn.LayerNorm(d_model),
                'fc1': nn.Linear(d_model, d_model * 2),
                'fc2': nn.Linear(d_model * 2, d_model)
            }))
            
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, channels, polarities, dt, mask):
        c_emb = self.channel_emb(channels)
        p_emb = self.polarity_emb(polarities)
        x = torch.cat([c_emb, p_emb], dim=-1)
        
        for layer in self.layers:
            residual = x
            x = layer['s4d'](x, dt)
            x = layer['norm'](x)
            x = F.gelu(layer['fc1'](x))
            x = layer['fc2'](x)
            x = x + residual
            
        x_masked = x * mask.unsqueeze(-1)
        sum_features = x_masked.sum(dim=1)
        lengths = mask.sum(dim=1, keepdim=True)
        pooled_features = sum_features / (lengths + 1e-9)
        
        logits = self.classifier(pooled_features)
        return logits