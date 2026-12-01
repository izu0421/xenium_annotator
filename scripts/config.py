"""Central configuration for jepa — cross-modal (protein/shape ↔ RNA) JEPA.

Single source of truth for paths, model dims, LoRA, EMA, and optimiser knobs.
See ``design.md`` and ``scripts/plan.md`` for the rationale.

Paths default to the sibling ``aaran`` project, whose crop cache and Xenium h5
we reuse (we do NOT re-crop or re-load the h5 by hand).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── Repo / sibling locations ─────────────────────────────────────────────────
# scripts/config.py  ->  <repo>/scripts/config.py  ->  jepa repo root is parent².
_REPO_ROOT = Path(__file__).resolve().parent.parent          # .../jepa
_WORKSPACE = _REPO_ROOT.parent                               # .../yy
_AARAN_ROOT = _WORKSPACE / "aaran"                           # sibling package


@dataclass
class Config:
    # ── Paths (reuse aaran's data + crop cache) ──────────────────────────────
    aaran_root: Path = _AARAN_ROOT
    dt_dir: Path = _AARAN_ROOT / "dt"                        # Xenium output
    crop_dir: Path = _AARAN_ROOT / "out" / "crops"          # per-cell crop cache
    out_dir: Path = _REPO_ROOT / "out"                      # our outputs

    # Local Qwen2.5-VL snapshot (already downloaded).
    qwen_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    hf_cache_dir: Path = Path("/home/yzy21/yy/huggingface")

    # ── Embedding / model dims ───────────────────────────────────────────────
    embed_dim: int = 768                # D — shared latent size
    l2_normalize: bool = True           # L2-normalise encoder outputs

    # RNA encoder (MLP 405 -> hidden -> D)
    rna_input_dim: int = 405            # full Xenium gene panel (set at runtime)
    rna_hidden_dim: int = 1024
    rna_use_full_panel: bool = True     # False -> only PROTEIN_TO_GENE markers

    # Image encoder (Qwen vision tower + LoRA + projection)
    image_size: int = 448               # crop resize (matches aaran crops)
    vision_pool: str = "mean"           # pool patch tokens -> [D_vision]
    stem: str = "stack"                 # "stack" (fixed 2->3) or "conv" (learned)
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Qwen2.5-VL vision attention uses a fused ``qkv`` projection + output
    # ``proj`` (not the language model's ``q_proj``/``k_proj``/... names).
    lora_targets: tuple[str, ...] = ("qkv", "proj")
    freeze_vision_base: bool = True
    grad_checkpoint: bool = True        # vision-tower activation-memory saving
    # Final LayerNorm on the image projection. It bounds the projection scale;
    # removing it under VICReg lets the image embeddings explode (std_img -> 6+,
    # covariance loss -> 1e6) since nothing else caps their magnitude. Keep on.
    proj_final_norm: bool = True

    # Predictor heads (JEPA predictors, 2-layer MLP D->D)
    head_hidden_dim: int = 1024

    # ── JEPA objective ───────────────────────────────────────────────────────
    # Objective mode:
    #   "vicreg" — symmetric VICReg: invariance(MSE) + variance + covariance on
    #     UN-normalised embeddings. No EMA, no predictor, no L2-norm-in-loss.
    #     Robust against collapse and directly optimises retrieval alignment.
    #   "byol"   — legacy predictor + EMA-target + direct align term (collapsed
    #     in practice; kept only for ablation).
    objective: str = "vicreg"
    ema_momentum: float = 0.996         # target-encoder EMA (byol mode only)
    ema_momentum_final: float = 1.0     # cosine-ramp momentum to this by end
    loss: str = "cosine"                # byol-mode predictor loss form

    # VICReg loss weights (Bardes et al. 2022 defaults: 25 / 25 / 1).
    # invariance pulls paired (img,rna) together; variance keeps per-dim std
    # >= 1 (anti-collapse); covariance decorrelates dims.
    vicreg_sim_coef: float = 25.0       # invariance (MSE between paired embeds)
    vicreg_std_coef: float = 25.0       # variance (hinge at std_target)
    vicreg_cov_coef: float = 1.0        # covariance (off-diagonal decorrelation)
    vicreg_std_target: float = 1.0

    # ── legacy byol-mode knobs (unused when objective="vicreg") ──────────────
    vicreg_lambda: float = 1.0
    align_lambda: float = 1.0

    # ── Optimisation ─────────────────────────────────────────────────────────
    batch_size: int = 64
    grad_accum: int = 1
    lr: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    epochs: int = 10
    amp_dtype: str = "bf16"             # H100 -> bfloat16
    num_workers: int = 8
    grad_clip: float = 1.0

    # ── Data split / subset ──────────────────────────────────────────────────
    channels: list[str] = field(default_factory=list)   # [] -> all channels
    val_frac: float = 0.1
    split_seed: int = 42
    max_cells: int = 0                  # 0 = all; small N for smoke tests
    subset_seed: int = 0

    # ── Misc ─────────────────────────────────────────────────────────────────
    device: str = "cuda"
    seed: int = 42
    log_every: int = 20
    ckpt_dir: Path = _REPO_ROOT / "out" / "ckpt"
    # Save a resumable checkpoint every N optimiser steps (0 = only at epoch end).
    # Epochs here are ~58k steps (~8h), so mid-epoch saves are essential on the
    # shared GPUs — a kill otherwise wipes hours of progress.
    ckpt_every_steps: int = 500
    val_every_steps: int = 2000         # run a quick val + best-ckpt check

    # ── Derived helpers ──────────────────────────────────────────────────────
    def out(self, name: str | Path) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir / name

    def aaran_config(self):
        """Return a configured ``aaran.config.Config`` pointing at the same data.

        Ensures the sibling ``aaran`` package is importable, then mirrors our
        paths so ``aaran.data`` reads the right h5 / crop cache.
        """
        _ensure_aaran_importable(self.aaran_root)
        from aaran.config import Config as AaranConfig  # noqa: E402

        return AaranConfig(
            dt_dir=self.dt_dir,
            out_dir=self.aaran_root / "out",
            crop_dir=self.crop_dir,
            image_size=self.image_size,
        )


def _ensure_aaran_importable(aaran_root: Path) -> None:
    """Put the workspace root on ``sys.path`` so ``import aaran`` works."""
    workspace = str(aaran_root.parent)
    if workspace not in sys.path:
        sys.path.insert(0, workspace)


def _check(label: str, path: Path) -> bool:
    ok = path.exists()
    mark = "ok " if ok else "MISSING"
    print(f"  [{mark}] {label:12s} {path}")
    return ok


if __name__ == "__main__":
    cfg = Config()
    print("jepa config — resolved paths:")
    all_ok = True
    all_ok &= _check("aaran_root", cfg.aaran_root)
    all_ok &= _check("dt_dir", cfg.dt_dir)
    all_ok &= _check("h5", cfg.dt_dir / "cell_feature_matrix.h5")
    all_ok &= _check("crop_dir", cfg.crop_dir)
    all_ok &= _check("hf_cache", cfg.hf_cache_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    _check("out_dir", cfg.out_dir)
    n_channels = (
        len([p for p in cfg.crop_dir.iterdir() if p.is_dir()])
        if cfg.crop_dir.exists() else 0
    )
    print(f"  crop channels found: {n_channels}")
    print(f"  embed_dim={cfg.embed_dim} batch={cfg.batch_size} lr={cfg.lr}")
    print("OK" if all_ok else "SOME PATHS MISSING")
