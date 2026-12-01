"""Embed every (cell, channel) crop with DINOv2 (KRONOS alternative).

DINOv2 is not marker-aware, so this keeps v1's dual-colour input: the
2-channel ``[DAPI, protein]`` crop is stacked to 3 channels
``[DAPI, protein, mean]`` and ImageNet-normalised. Marker identity is
restored later by a learned marker embedding in the JEPA projector
(``use_marker_embedding`` in config).

Intensity normalisation is global per-channel (see norm_stats.py), not
per-crop: protein intensity is a proxy for abundance, so rescaling each
crop to its own max would erase the cross-cell abundance differences the
model is supposed to learn. Run ``norm_stats.py`` once before this script.

Output (same schema as embed_kronos.py, swappable via config):
    out/dinov2_embeddings.parquet   cell_id, channel, img_<i>...

Usage:
    python norm_stats.py                    # once, before (re-)embedding
    python embed_dinov2.py                  # all pairs
    python embed_dinov2.py --max-cells 512  # smoke
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F

from config import Config

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def load_norm_stats(cfg: Config) -> dict:
    path = cfg.out(cfg.norm_stats_file)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run `python norm_stats.py` first "
            "to compute global per-channel intensity bounds.")
    with open(path) as f:
        return json.load(f)


def load_dinov2(cfg: Config):
    """Load frozen DINOv2 via torch.hub (cached under hf/torch hub cache)."""
    torch.hub.set_dir(str(cfg.hf_cache_dir / "torch_hub"))
    model = torch.hub.load("facebookresearch/dinov2", cfg.dinov2_model)
    model.eval().to(cfg.device)
    embed_dim = model.embed_dim
    return model, embed_dim


def _load_tile(path: str, size: int, channel: str, stats: dict) -> torch.Tensor:
    """Read crop tif -> [3, size, size]: [DAPI, protein, mean], normalised."""
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None]
    dapi = arr[0].astype(np.float32)
    prot = arr[1].astype(np.float32) if arr.shape[0] > 1 else dapi
    img = np.stack([dapi, prot], axis=0)                    # [2, h, w]
    t = torch.from_numpy(img)[None]                         # [1,2,h,w]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0]
    # Global per-channel log1p + clip-normalise to [0,1] (fixed dataset-wide
    # bounds from norm_stats.py, not each crop's own max) — preserves
    # cross-cell intensity differences instead of erasing them.
    t = torch.log1p(t)
    s = stats[channel]
    lo = torch.tensor([s["dapi_lo"], s["prot_lo"]]).view(2, 1, 1)
    hi = torch.tensor([s["dapi_hi"], s["prot_hi"]]).view(2, 1, 1)
    t = ((t - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    # 2 -> 3 channels: [DAPI, protein, mean].
    t = torch.cat([t, t.mean(dim=0, keepdim=True)], dim=0)  # [3,S,S]
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def embed_pairs(cfg: Config, pairs: pd.DataFrame, out_path) -> None:
    model, embed_dim = load_dinov2(cfg)
    print(f"[dinov2] {cfg.dinov2_model} loaded; embed_dim={embed_dim}")
    stats = load_norm_stats(cfg)

    rows_meta: list[dict] = []
    feats: list[np.ndarray] = []
    batch_imgs: list[torch.Tensor] = []
    batch_meta: list[dict] = []

    def flush():
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).to(cfg.device)          # [B,3,S,S]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            emb = model(x)                                  # [B, embed_dim] CLS
        feats.append(emb.float().cpu().numpy())
        rows_meta.extend(batch_meta)
        batch_imgs, batch_meta = [], []

    for _, r in pairs.iterrows():
        try:
            tile = _load_tile(r["crop_path"], cfg.dinov2_input_size, r["channel"], stats)
        except Exception as e:
            print(f"[dinov2] skip {r['crop_path']}: {e}")
            continue
        batch_imgs.append(tile)
        batch_meta.append({"cell_id": r["cell_id"], "channel": r["channel"]})
        if len(batch_imgs) >= cfg.dinov2_batch_size:
            flush()
            if len(rows_meta) % 20_000 < cfg.dinov2_batch_size:
                print(f"[dinov2] embedded {len(rows_meta)} tiles", flush=True)
    flush()

    X = np.concatenate(feats) if feats else np.zeros((0, embed_dim), np.float32)
    df = pd.DataFrame(rows_meta)
    for i in range(X.shape[1]):
        df[f"img_{i}"] = X[:, i]
    df.to_parquet(out_path, index=False)
    print(f"[dinov2] wrote {len(df)} rows x {X.shape[1]} dims -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)

    cfg = Config()
    pairs = pd.read_parquet(cfg.pairs_index_path())
    if args.max_cells:
        keep = pd.Series(pairs["cell_id"].unique()).sample(
            args.max_cells, random_state=cfg.subset_seed)
        pairs = pairs[pairs["cell_id"].isin(set(keep))].reset_index(drop=True)
    print(f"[dinov2] embedding {len(pairs)} (cell,channel) tiles")
    embed_pairs(cfg, pairs, cfg.out(cfg.dinov2_embeddings_file))


if __name__ == "__main__":
    main()
