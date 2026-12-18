from __future__ import annotations
import torch
import torch.nn as nn

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, mlp_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_dim, d_model), nn.Dropout(dropout))
        self.last_attention = None      

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.norm1(z)
        a, w = self.attn(h, h, h)      
        self.last_attention = w.detach()
        z = z + a                          
        return z + self.mlp(self.norm2(z))


class TransformerClassifier(nn.Module):
    def __init__(self, n_features: int, n_static: int, n_classes: int, seq_len: int, d_model: int = 64, heads: int = 4, blocks: int = 3, mlp_dim: int = 128, dropout: float = 0.1, use_pos_enc: bool = True):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)                    
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.use_pos_enc = use_pos_enc
        self.pos = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))  
        nn.init.trunc_normal_(self.pos, std=0.02)                      
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, heads, mlp_dim, dropout) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d_model)
        self.n_static = n_static
        self.head = nn.Sequential(nn.Linear(d_model + n_static, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor | None = None) -> torch.Tensor:
        z = self.embed(x_seq)                                           
        z = torch.cat([self.cls_token.expand(len(z), -1, -1), z], dim=1)  
        if self.use_pos_enc:
            z = z + self.pos[:, : z.shape[1]]                            
        z = self.drop(z)
        for blk in self.blocks:
            z = blk(z)
        cls = self.norm(z[:, 0])                                         
        if self.n_static > 0 and x_static is not None:
            cls = torch.cat([cls, x_static], dim=1)
        return self.head(cls)


class LSTMClassifier(nn.Module):
    def __init__(self, n_features: int, n_static: int, n_classes: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2, **_):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.n_static = n_static
        self.head = nn.Sequential(nn.Linear(hidden + n_static, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x_seq, x_static=None):
        _, (h, _) = self.lstm(x_seq)
        out = h[-1]                                                       
        if self.n_static > 0 and x_static is not None:
            out = torch.cat([out, x_static], dim=1)
        return self.head(out)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, n_static: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x_seq, x_static):
        _, (h, _) = self.lstm(x_seq)
        return self.head(torch.cat([h[-1], x_static], dim=1)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)