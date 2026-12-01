"""JEPA predictor heads.

Head A predicts the RNA embedding from the image/shape embedding (img → rna).
Head B predicts the image/shape embedding from the RNA embedding (rna → img).
Each is a 2-layer MLP ``D → hidden → D`` (the JEPA "predictor").
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Predictor(nn.Module):
    """2-layer MLP predictor with a BatchNorm bottleneck (BYOL-style)."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


if __name__ == "__main__":
    head = Predictor()
    z = torch.randn(4, 768)
    out = head(z)
    print(f"[heads] out={tuple(out.shape)}")
    assert out.shape == (4, 768)
    print("OK")
