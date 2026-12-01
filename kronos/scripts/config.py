"""Central configuration for kronos-jepa.

JEPA v2: frozen KRONOS stain embeddings + frozen scVI GEX embeddings, with
small trainable projectors into a shared latent space (VICReg objective).

Paths default to the sibling ``aaran`` project (crop cache + Xenium h5) and
reuse the pair index built by the v1 project (``../qwen``) when present.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── Repo / sibling locations ─────────────────────────────────────────────────
# scripts/config.py -> <repo>/kronos/scripts/config.py
_KRONOS_ROOT = Path(__file__).resolve().parent.parent      # .../jepa/kronos
_JEPA_ROOT = _KRONOS_ROOT.parent                            # .../jepa
_WORKSPACE = _JEPA_ROOT.parent                              # .../yy
_AARAN_ROOT = _WORKSPACE / "aaran"
_QWEN_ROOT = _JEPA_ROOT / "qwen"                            # v1 project


@dataclass
class Config:
    # ── Paths ────────────────────────────────────────────────────────────────
    aaran_root: Path = _AARAN_ROOT
    dt_dir: Path = _AARAN_ROOT / "dt"                       # Xenium output
    crop_dir: Path = _AARAN_ROOT / "out" / "crops"          # per-cell crop cache
    qwen_out_dir: Path = _QWEN_ROOT / "out"                 # v1 artifacts (pair index, rna cache)
    out_dir: Path = _KRONOS_ROOT / "out"

    # Image backend: "kronos" (marker-aware, HF access granted, embed done) or
    # "dinov2" (marker-blind, needs the learned marker embedding to compensate)
    image_backend: str = "kronos"

    # KRONOS (gated HF model; downloaded via huggingface_hub)
    kronos_model_id: str = "MahmoodLab/KRONOS"
    hf_cache_dir: Path = Path("/home/yzy21/yy/huggingface")
    kronos_input_size: int = 224            # KRONOS patch input resolution
    kronos_batch_size: int = 256            # inference batch (single-channel tiles)

    # DINOv2 (torch.hub facebookresearch/dinov2)
    dinov2_model: str = "dinov2_vitb14"     # ViT-B/14 distilled
    dinov2_input_size: int = 224            # must be multiple of 14
    dinov2_batch_size: int = 512

    # Global intensity normalisation (replaces old per-crop max-norm; see
    # norm_stats.py). Percentiles are in log1p pixel-value space, computed
    # once per channel from a random crop sample.
    norm_stats_file: str = "norm_stats.json"
    norm_sample_per_channel: int = 3000
    norm_clip_lo: float = 1.0
    norm_clip_hi: float = 99.0

    # Marker embedding: restores marker identity for non-marker-aware backends
    # (a learned per-channel vector concatenated before the stain projector).
    use_marker_embedding: bool = True
    marker_embed_dim: int = 32

    # scVI
    scvi_latent_dim: int = 32               # scVI latent size (n_latent)
    scvi_max_epochs: int = 50
    scvi_batch_size: int = 1024

    # ── JEPA dims ────────────────────────────────────────────────────────────
    embed_dim: int = 256                    # shared latent D
    kronos_embed_dim: int = 0               # inferred from embedding table at runtime
    proj_hidden_dim: int = 1024             # projector MLP hidden width
    l2_normalize: bool = True               # L2-norm at export/eval time

    # ── Cross-modal objective: in-batch InfoNCE + light anti-collapse regularisers.
    # (Replaces raw-MSE VICReg, which could satisfy invariance/variance/covariance
    # by matching population-level statistics without real per-cell correspondence.)
    reg_std_coef: float = 1.0
    reg_cov_coef: float = 0.04
    vicreg_std_target: float = 1.0

    # ── Marker attention pooling: fuses a cell's full multi-channel stain panel
    # into one profile (see models/jepa.py:MarkerPool) instead of aligning each
    # channel independently to the same RNA target.
    pool_heads: int = 4
    pool_dropout: float = 0.1

    # ── Optimisation (cheap: MLPs over cached vectors) ───────────────────────
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    epochs: int = 30
    num_workers: int = 4
    grad_clip: float = 1.0

    # ── Data split / subset ──────────────────────────────────────────────────
    channels: list[str] = field(default_factory=list)       # [] -> all
    val_frac: float = 0.1
    split_seed: int = 42
    max_cells: int = 0                      # 0 = all; small N for smoke tests
    subset_seed: int = 0

    # ── Misc ─────────────────────────────────────────────────────────────────
    device: str = "cuda"
    seed: int = 42
    log_every: int = 50
    ckpt_dir: Path = _KRONOS_ROOT / "out" / "ckpt"
    ckpt_every_steps: int = 2000
    val_every_steps: int = 2000

    # ── Artifact names ───────────────────────────────────────────────────────
    kronos_embeddings_file: str = "kronos_embeddings.parquet"
    dinov2_embeddings_file: str = "dinov2_embeddings.parquet"
    scvi_embeddings_file: str = "scvi_embeddings.parquet"
    scvi_model_dir: str = "scvi_model"
    jepa_embeddings_file: str = "jepa_embeddings.parquet"

    @property
    def image_embeddings_file(self) -> str:
        """Active image-embedding table, selected by ``image_backend``."""
        return (self.dinov2_embeddings_file if self.image_backend == "dinov2"
                else self.kronos_embeddings_file)

    # ── Derived helpers ──────────────────────────────────────────────────────
    def out(self, name: str | Path) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir / name

    def pairs_index_path(self) -> Path:
        """Reuse the v1 pair index when it exists, else build our own copy."""
        v1 = self.qwen_out_dir / "pairs_index.parquet"
        if v1.exists():
            return v1
        return self.out("pairs_index.parquet")


def _ensure_aaran_importable(aaran_root: Path) -> None:
    workspace = str(aaran_root.parent)
    if workspace not in sys.path:
        sys.path.insert(0, workspace)


def _check(label: str, path: Path) -> bool:
    ok = path.exists()
    mark = "ok " if ok else "MISSING"
    print(f"  [{mark}] {label:16s} {path}")
    return ok


if __name__ == "__main__":
    cfg = Config()
    print("kronos-jepa config — resolved paths:")
    all_ok = True
    all_ok &= _check("aaran_root", cfg.aaran_root)
    all_ok &= _check("dt_dir", cfg.dt_dir)
    all_ok &= _check("h5", cfg.dt_dir / "cell_feature_matrix.h5")
    all_ok &= _check("crop_dir", cfg.crop_dir)
    all_ok &= _check("hf_cache", cfg.hf_cache_dir)
    _check("qwen_out (v1)", cfg.qwen_out_dir)
    _check("pairs_index", cfg.pairs_index_path())
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    _check("out_dir", cfg.out_dir)
    print(f"  embed_dim={cfg.embed_dim} scvi_latent={cfg.scvi_latent_dim} "
          f"batch={cfg.batch_size} lr={cfg.lr}")
    print("OK" if all_ok else "SOME PATHS MISSING")
