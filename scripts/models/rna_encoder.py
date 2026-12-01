"""RNA encoder — light MLP over log1p transcript counts.

Maps a per-cell ``[G]`` gene-count vector (``G=405`` full panel) to a ``D``-dim
embedding in the shared JEPA latent space. Trained from scratch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNAEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 405,
        hidden_dim: int = 1024,
        embed_dim: int = 768,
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

    def forward(self, rna: torch.Tensor, normalize: bool | None = None) -> torch.Tensor:
        z = self.net(rna)
        do_norm = self.l2_normalize if normalize is None else normalize
        if do_norm:
            z = F.normalize(z, dim=-1)
        return z


if __name__ == "__main__":
    enc = RNAEncoder()
    x = torch.randn(4, 405)
    z = enc(x)
    n_params = sum(p.numel() for p in enc.parameters())
    print(f"[rna_encoder] out={tuple(z.shape)} params={n_params/1e6:.2f}M "
          f"norm={z.norm(dim=-1).mean():.3f}")
    assert z.shape == (4, 768)
    print("OK")
