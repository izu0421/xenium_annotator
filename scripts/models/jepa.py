"""JEPA wrapper — online + EMA-target encoders, predictor heads, combined loss.

Objective (per paired batch of ``(image, rna)``):
  online:  ``z_img = ImageEncoder(image)``, ``z_rna = RNAEncoder(rna)``
  target:  ``t_img``, ``t_rna``  (EMA weights, no grad — ``sg[·]``)
  predict: ``HeadA(z_img) ≈ t_rna``   (img → rna)
           ``HeadB(z_rna) ≈ t_img``   (rna → img)

  L = L_A + L_B + λ · L_vicreg(z_img, z_rna)

L_A / L_B are cosine (or smooth-L1) prediction losses against the stop-gradient
target embeddings. EMA of the target encoders is the anti-collapse mechanism;
the optional VICReg variance+covariance term is an extra collapse guard.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # imported as a package (from train.py, cwd=scripts/)
    from models.heads import Predictor
    from models.image_encoder import ImageEncoder
    from models.rna_encoder import RNAEncoder
except ModuleNotFoundError:  # run directly (python models/jepa.py)
    from heads import Predictor
    from image_encoder import ImageEncoder
    from rna_encoder import RNAEncoder


def _pred_loss(pred: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    target = target.detach()
    if kind == "smoothl1":
        p = F.normalize(pred, dim=-1)
        t = F.normalize(target, dim=-1)
        return F.smooth_l1_loss(p, t)
    # cosine (default)
    return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def _std_loss(z: torch.Tensor, std_target: float) -> torch.Tensor:
    """Variance hinge: keep each dim's std >= ``std_target`` (anti-collapse)."""
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(std_target - std).mean()


def _cov_loss(z: torch.Tensor) -> torch.Tensor:
    """Covariance term: push off-diagonal feature covariances toward 0."""
    n, d = z.shape
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / d


class JEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = ImageEncoder(cfg)
        self.rna_encoder = RNAEncoder(
            input_dim=cfg.rna_input_dim,
            hidden_dim=cfg.rna_hidden_dim,
            embed_dim=cfg.embed_dim,
            l2_normalize=cfg.l2_normalize,
        )
        self.head_a = Predictor(cfg.embed_dim, cfg.head_hidden_dim)  # img -> rna
        self.head_b = Predictor(cfg.embed_dim, cfg.head_hidden_dim)  # rna -> img

        # Materialise the image encoder's LazyLinear projection with a dummy
        # forward so parameters exist before we deepcopy for the EMA target.
        self._materialize_lazy()

        self.objective = getattr(cfg, "objective", "vicreg")
        # EMA target encoders are only needed for the (legacy) byol objective.
        self.target_image = self.target_rna = None
        if self.objective == "byol":
            self.target_image = copy.deepcopy(self.image_encoder)
            self.target_rna = copy.deepcopy(self.rna_encoder)
            for p in self.target_image.parameters():
                p.requires_grad_(False)
            for p in self.target_rna.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def _materialize_lazy(self) -> None:
        param = next(self.image_encoder.parameters())
        dummy = torch.zeros(
            1, 2, self.cfg.image_size, self.cfg.image_size,
            device=param.device, dtype=torch.float32)
        was_training = self.image_encoder.training
        self.image_encoder.eval()
        self.image_encoder(dummy, ["_"])
        self.image_encoder.train(was_training)

    # ── EMA ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        if self.target_image is None:          # vicreg objective: no EMA targets
            return
        for online, target in (
            (self.image_encoder, self.target_image),
            (self.rna_encoder, self.target_rna),
        ):
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)
            for bo, bt in zip(online.buffers(), target.buffers()):
                bt.copy_(bo)

    # ── forward / loss ───────────────────────────────────────────────────────
    def forward(self, images: torch.Tensor, channels, rna: torch.Tensor) -> dict:
        if self.objective == "byol":
            return self._forward_byol(images, channels, rna)
        return self._forward_vicreg(images, channels, rna)

    def _forward_vicreg(self, images, channels, rna) -> dict:
        """Symmetric VICReg on UN-normalised embeddings.

        L = sim_coef · MSE(z_img, z_rna)            (invariance / alignment)
          + std_coef · [std_hinge(z_img)+std_hinge(z_rna)]  (variance)
          + cov_coef · [cov(z_img)+cov(z_rna)]      (covariance / decorrelation)

        The invariance term does the cross-modal pulling; variance+covariance
        prevent the collapse the direct cosine-align term caused before.
        """
        cfg = self.cfg
        # UN-normalised: VICReg's variance term needs unconstrained magnitudes.
        h_img = self.image_encoder(images, channels, normalize=False)
        h_rna = self.rna_encoder(rna, normalize=False)

        sim = F.mse_loss(h_img, h_rna)
        std = _std_loss(h_img, cfg.vicreg_std_target) + _std_loss(h_rna, cfg.vicreg_std_target)
        cov = _cov_loss(h_img) + _cov_loss(h_rna)
        loss = cfg.vicreg_sim_coef * sim + cfg.vicreg_std_coef * std + cfg.vicreg_cov_coef * cov

        with torch.no_grad():
            z_img = F.normalize(h_img, dim=-1)
            z_rna = F.normalize(h_rna, dim=-1)
            std_img = h_img.std(dim=0).mean()
            std_rna = h_rna.std(dim=0).mean()
            align = F.cosine_similarity(z_img, z_rna, dim=-1).mean()

        return {
            "loss": loss, "loss_a": sim.detach(), "loss_b": cov.detach(),
            "align_loss": std.detach(), "vicreg": (std + cov).detach(),
            "std_img": std_img, "std_rna": std_rna, "align": align,
            "z_img": z_img.detach(), "z_rna": z_rna.detach(),
        }

    def _forward_byol(self, images: torch.Tensor, channels, rna: torch.Tensor) -> dict:
        # Raw (pre-L2-norm) features: VICReg needs unconstrained variance, and
        # normalising afterwards keeps prediction/alignment on the unit sphere.
        h_img = self.image_encoder(images, channels, normalize=False)
        h_rna = self.rna_encoder(rna, normalize=False)
        z_img = F.normalize(h_img, dim=-1)
        z_rna = F.normalize(h_rna, dim=-1)

        with torch.no_grad():
            t_img = self.target_image(images, channels)
            t_rna = self.target_rna(rna)

        pred_rna = self.head_a(z_img)
        pred_img = self.head_b(z_rna)

        loss_a = _pred_loss(pred_rna, t_rna, self.cfg.loss)
        loss_b = _pred_loss(pred_img, t_img, self.cfg.loss)
        loss = loss_a + loss_b

        # Direct cross-modal alignment: pull each online embedding toward the
        # OTHER modality's EMA target (stop-grad). This is what retrieval uses;
        # the predictor loss alone left z_img/z_rna unaligned.
        align_loss = torch.zeros((), device=images.device)
        if getattr(self.cfg, "align_lambda", 0.0) > 0:
            align_loss = (
                (1.0 - F.cosine_similarity(z_img, t_rna.detach(), dim=-1)).mean()
                + (1.0 - F.cosine_similarity(z_rna, t_img.detach(), dim=-1)).mean()
            )
            loss = loss + self.cfg.align_lambda * align_loss

        vic = torch.zeros((), device=images.device)
        if self.cfg.vicreg_lambda > 0:
            vic = _std_loss(h_img, self.cfg.vicreg_std_target) + _cov_loss(h_img) \
                + _std_loss(h_rna, self.cfg.vicreg_std_target) + _cov_loss(h_rna)
            loss = loss + self.cfg.vicreg_lambda * vic

        with torch.no_grad():
            # Collapse monitors on the RAW features (meaningful variance/rank).
            std_img = h_img.std(dim=0).mean()
            std_rna = h_rna.std(dim=0).mean()
            align = F.cosine_similarity(z_img, z_rna, dim=-1).mean()

        return {
            "loss": loss, "loss_a": loss_a.detach(), "loss_b": loss_b.detach(),
            "align_loss": align_loss.detach(),
            "vicreg": vic.detach(), "std_img": std_img, "std_rna": std_rna,
            "align": align, "z_img": z_img.detach(), "z_rna": z_rna.detach(),
        }

    def trainable_parameters(self):
        for m in (self.image_encoder, self.rna_encoder, self.head_a, self.head_b):
            for p in m.parameters():
                if p.requires_grad:
                    yield p


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import Config

    cfg = Config()          # objective="vicreg" by default
    model = JEPA(cfg).to("cuda")
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)

    B, S = 4, cfg.image_size
    img = torch.rand(B, 2, S, S, device="cuda")
    rna = torch.rand(B, cfg.rna_input_dim, device="cuda")
    chans = ["CD8A", "CD4", "CD20", "CD68"]

    losses = []
    for step in range(5):
        out = model(img, chans, rna)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        model.ema_update(cfg.ema_momentum)
        losses.append(out["loss"].item())
        print(f"step {step}: loss={out['loss']:.4f} A={out['loss_a']:.4f} "
              f"B={out['loss_b']:.4f} vic={out['vicreg']:.4f} "
              f"std_img={out['std_img']:.4f} std_rna={out['std_rna']:.4f} "
              f"align={out['align']:.4f}")
    assert losses[-1] < losses[0], "loss did not decrease"
    print("OK — loss decreased, no instant collapse")
