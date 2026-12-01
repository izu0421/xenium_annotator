"""JEPA over frozen KRONOS/DINOv2 + scVI embeddings.

Each cell's full multi-channel stain panel is fused into one profile via
learned-query attention pooling (``MarkerPool``) before cross-modal
alignment — a single channel (especially one the cell doesn't express) is
usually too uninformative to identify one specific cell on its own.

    h_c      = ProjK([kronos_vec_c ; marker_embed(c)])     per channel c
    z_stain  = normalize(MarkerPool({h_c}_c, mask))
    z_gex    = normalize(ProjS(scvi_vec))

    L = InfoNCE(z_stain, z_gex)                             (in-batch negatives)
      + reg_std · [std_hinge(h_stain) + std_hinge(h_gex)]   (anti-collapse)
      + reg_cov · [cov(h_stain) + cov(h_gex)]

InfoNCE replaces the earlier raw-MSE VICReg similarity term: matching
unnormalized projector outputs by MSE can be satisfied by matching
population-level statistics without real per-cell correspondence, which is
consistent with the earlier near-chance retrieval despite a healthy-looking
paired/unpaired cosine gap.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.projectors import Projector
except ModuleNotFoundError:
    from projectors import Projector


def _std_loss(z: torch.Tensor, std_target: float) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(std_target - std).mean()


def _cov_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / d


class MarkerPool(nn.Module):
    """Single learned-query attention pool over a cell's channel embeddings.

    Lets the model weigh each marker by how much signal it carries for that
    specific cell (e.g. a strong CD8 stain on an actual T cell vs. blank
    background on a stromal cell), instead of forcing every channel through
    the same fixed aggregation. Returns the per-channel attention weights
    alongside the pooled vector so they can be inspected later.
    """

    def __init__(self, embed_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        # h: [B, C, D] per-channel embeddings; mask: [B, C] bool, True = real channel.
        q = self.query.expand(h.shape[0], -1, -1)
        pooled, weights = self.attn(
            q, h, h, key_padding_mask=~mask, need_weights=True, average_attn_weights=True)
        return self.norm(pooled.squeeze(1)), weights.squeeze(1)  # [B,D], [B,C]


class KronosJEPA(nn.Module):
    def __init__(self, cfg, kronos_dim: int, scvi_dim: int, n_channels: int = 32):
        super().__init__()
        self.cfg = cfg
        self.use_marker_embedding = getattr(cfg, "use_marker_embedding", False)
        marker_dim = getattr(cfg, "marker_embed_dim", 32) if self.use_marker_embedding else 0
        if self.use_marker_embedding:
            # Learned per-channel vector: restores marker identity for
            # non-marker-aware image backends (e.g. DINOv2).
            self.marker_embed = nn.Embedding(n_channels, marker_dim)
        self.stain_proj = Projector(
            input_dim=kronos_dim + marker_dim, hidden_dim=cfg.proj_hidden_dim,
            embed_dim=cfg.embed_dim, l2_normalize=False)
        self.pool = MarkerPool(cfg.embed_dim, n_heads=cfg.pool_heads, dropout=cfg.pool_dropout)
        self.gex_proj = Projector(
            input_dim=scvi_dim, hidden_dim=cfg.proj_hidden_dim,
            embed_dim=cfg.embed_dim, l2_normalize=False)
        # Learnable temperature (CLIP-style), clamped to avoid blowing up.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, kronos_vecs: torch.Tensor, channels: torch.Tensor,
                mask: torch.Tensor, scvi_vec: torch.Tensor) -> dict:
        cfg = self.cfg
        B, C, _ = kronos_vecs.shape
        stain_in = kronos_vecs
        if self.use_marker_embedding:
            # channels: LongTensor [B, C] of channel-vocab indices.
            stain_in = torch.cat([kronos_vecs, self.marker_embed(channels)], dim=-1)
        h_per_channel = self.stain_proj(
            stain_in.reshape(B * C, -1), normalize=False).reshape(B, C, -1)
        h_stain, attn_w = self.pool(h_per_channel, mask)
        h_gex = self.gex_proj(scvi_vec, normalize=False)

        z_stain = F.normalize(h_stain, dim=-1)
        z_gex = F.normalize(h_gex, dim=-1)

        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (z_stain @ z_gex.T)
        labels = torch.arange(B, device=logits.device)
        contrastive = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

        std = _std_loss(h_stain, cfg.vicreg_std_target) + _std_loss(h_gex, cfg.vicreg_std_target)
        cov = _cov_loss(h_stain) + _cov_loss(h_gex)
        loss = contrastive + cfg.reg_std_coef * std + cfg.reg_cov_coef * cov

        with torch.no_grad():
            align = F.cosine_similarity(z_stain, z_gex, dim=-1).mean()

        return {
            "loss": loss, "contrastive": contrastive.detach(),
            "std": std.detach(), "cov": cov.detach(), "align": align,
            "z_img": z_stain.detach(), "z_rna": z_gex.detach(),
            "attn_weights": attn_w.detach(),
        }

    def trainable_parameters(self):
        for p in self.parameters():
            if p.requires_grad:
                yield p


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import Config

    cfg = Config()
    model = KronosJEPA(cfg, kronos_dim=1024, scvi_dim=cfg.scvi_latent_dim, n_channels=27)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)

    B, C = 64, 5
    k = torch.randn(B, C, 1024)
    s = torch.randn(B, cfg.scvi_latent_dim)
    ch = torch.randint(0, 27, (B, C))
    mask = torch.ones(B, C, dtype=torch.bool)
    mask[:, -1] = False  # exercise padding/masking

    losses = []
    for step in range(10):
        out = model(k, ch, mask, s)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        losses.append(out["loss"].item())
        print(f"step {step}: loss={out['loss']:.4f} contrastive={out['contrastive']:.4f} "
              f"std={out['std']:.4f} cov={out['cov']:.4f} align={out['align']:.4f}")
    assert losses[-1] < losses[0], "loss did not decrease"
    print("OK")
