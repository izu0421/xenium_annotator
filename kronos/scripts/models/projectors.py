"""Trainable projector MLPs over the frozen foundation-model embeddings.

KRONOS stain embedding  [Dk] ──proj──▶ shared latent [D]
scVI GEX latent         [Ds] ──proj──▶ shared latent [D]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 1024,
        embed_dim: int = 256,
        l2_normalize: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.l2_normalize = l2_normalize
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor, normalize: bool | None = None) -> torch.Tensor:
        z = self.net(x)
        do_norm = self.l2_normalize if normalize is None else normalize
        if do_norm:
            z = F.normalize(z, dim=-1)
        return z


if __name__ == "__main__":
    p = Projector(input_dim=1024, embed_dim=256)
    x = torch.randn(4, 1024)
    z = p(x)
    print(f"[projector] out={tuple(z.shape)} norm={z.norm(dim=-1).mean():.3f}")
    assert z.shape == (4, 256)
    print("OK")
