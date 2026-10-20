import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing import List, Tuple

class TabularDataset(Dataset):
    def __init__(self, x_num: torch.Tensor, x_cat: torch.Tensor, y: torch.Tensor = None):
        self.x_num = x_num
        self.x_cat = x_cat
        self.y = y

    def __len__(self):
        return len(self.x_num)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_num[idx], self.x_cat[idx], self.y[idx]
        return self.x_num[idx], self.x_cat[idx]


class ResNetBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """
    Residual Multilayer Perceptron for Multimodal Tabular & Geospatial Features.
    Supports continuous features and categorical embeddings with residual skip connections.
    """
    def __init__(
        self,
        num_features: int,
        cat_cardinalities: List[int],
        hidden_dim: int = 128,
        num_blocks: int = 3,
        dropout: float = 0.2,
        out_dim: int = 1
    ):
        super().__init__()
        
        # Categorical Embeddings
        self.embeddings = nn.ModuleList([
            nn.Embedding(card + 1, min(32, max(4, card // 2)))
            for card in cat_cardinalities
        ])
        total_emb_dim = sum(e.embedding_dim for e in self.embeddings)
        
        # Numerical Projection
        in_dim = num_features + total_emb_dim
        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU()
        )
        
        # Residual Blocks
        self.blocks = nn.ModuleList([
            ResNetBlock(hidden_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])
        
        # Output Head
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        # Embed categoricals
        if len(self.embeddings) > 0 and x_cat is not None and x_cat.shape[1] > 0:
            embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            cat_rep = torch.cat(embs, dim=1)
            x = torch.cat([x_num, cat_rep], dim=1)
        else:
            x = x_num
            
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
            
        out = self.head(h)
        return out


class SwiGLUBlock(nn.Module):
    """
    SwiGLU Gated Feed-Forward Block for Tabular Data.
    Outperforms standard ReLU/GELU MLPs in tabular and language representations.
    """
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_dim)
        self.w_gate = nn.Linear(in_dim, hidden_dim)
        self.w_val = nn.Linear(in_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.w_out = nn.Linear(hidden_dim, in_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate = self.silu(self.w_gate(h))
        val = self.w_val(h)
        out = self.drop(self.w_out(gate * val))
        return x + out


class TabularSwiGLUNet(nn.Module):
    """
    Deep Gated SwiGLU Network for Multimodal Tabular & Geospatial Features.
    """
    def __init__(
        self,
        num_features: int,
        cat_cardinalities: List[int],
        hidden_dim: int = 128,
        num_blocks: int = 3,
        dropout: float = 0.2,
        out_dim: int = 1
    ):
        super().__init__()
        
        # Categorical Embeddings
        self.embeddings = nn.ModuleList([
            nn.Embedding(card + 1, min(32, max(4, card // 2)))
            for card in cat_cardinalities
        ])
        total_emb_dim = sum(e.embedding_dim for e in self.embeddings)
        
        in_dim = num_features + total_emb_dim
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU()
        )
        
        self.blocks = nn.ModuleList([
            SwiGLUBlock(hidden_dim, hidden_dim * 2, dropout=dropout)
            for _ in range(num_blocks)
        ])
        
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) > 0 and x_cat is not None and x_cat.shape[1] > 0:
            embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            cat_rep = torch.cat(embs, dim=1)
            x = torch.cat([x_num, cat_rep], dim=1)
        else:
            x = x_num
            
        h = self.proj_in(x)
        for block in self.blocks:
            h = block(h)
            
        return self.head(h)

