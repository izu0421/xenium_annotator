"""Embed every (cell, channel) crop with the KRONOS foundation model.

KRONOS (Mahmood Lab) is a marker-aware spatial-proteomics encoder. Verified
API (kronos==0.1.0):

    model, precision, embed_dim = create_model_from_pretrained(
        checkpoint_path="hf_hub:MahmoodLab/KRONOS", cache_dir=...)
    # x: [B, num_markers, H, W]; marker_ids: list of B tensors of marker ids
    cls_feats, marker_feats, token_feats = model(x, marker_ids=ids)
    # marker_feats: [B, num_markers, embed_dim] — mean-pooled patch tokens per marker

We feed one marker per tile (num_markers=1: the protein channel) and take
``marker_feats[:, 0]``. Marker ids come from the repo's marker_metadata.csv
(name -> embedding id); unknown markers fall back to id 0.

Output:
    out/kronos_embeddings.parquet   cell_id, channel, kronos_<i>...

Usage:
    python embed_kronos.py                  # all pairs
    python embed_kronos.py --max-cells 512  # smoke
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F

from config import Config


def load_kronos(cfg: Config):
    """Load the (frozen) KRONOS model + marker metadata from the HF hub."""
    from kronos import create_model_from_pretrained

    model, precision, embed_dim = create_model_from_pretrained(
        checkpoint_path=f"hf_hub:{cfg.kronos_model_id}",
        cache_dir=str(cfg.hf_cache_dir),
    )
    model.eval().to(cfg.device)

    marker_map = load_marker_map(cfg)
    return model, precision, embed_dim, marker_map


def load_marker_map(cfg: Config) -> dict[str, int]:
    """marker name (normalised) -> marker embedding id, from marker_metadata.csv."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            cfg.kronos_model_id, "marker_metadata.csv", cache_dir=str(cfg.hf_cache_dir))
        meta = pd.read_csv(path)
        name_col = next(c for c in meta.columns if "name" in c.lower() or "marker" in c.lower())
        id_col = next(c for c in meta.columns if "id" in c.lower() or "index" in c.lower())
        out = {}
        for _, r in meta.iterrows():
            out[_norm(str(r[name_col]))] = int(r[id_col])
        print(f"[kronos] marker vocabulary: {len(out)} markers")
        return out
    except Exception as e:
        print(f"[kronos] marker metadata unavailable ({e}); all markers -> id 0")
        return {}


def _norm(name: str) -> str:
    return name.upper().replace("-", "").replace("_", "").replace(" ", "")


def marker_token_id(marker_map: dict[str, int], channel: str) -> int:
    return marker_map.get(_norm(channel), 0)


def _load_protein_tile(path: str, size: int) -> torch.Tensor:
    """Read crop tif -> [size, size] float32 in [0,1] (protein page)."""
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None]
    prot = arr[1].astype(np.float32) if arr.shape[0] > 1 else arr[0].astype(np.float32)
    t = torch.from_numpy(prot)[None, None]                  # [1,1,h,w]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = torch.log1p(t)
    t = t / t.amax().clamp_min(1e-6)
    return t[0, 0]                                           # [size, size]


@torch.no_grad()
def embed_pairs(cfg: Config, pairs: pd.DataFrame, out_path) -> None:
    model, precision, embed_dim, marker_map = load_kronos(cfg)
    print(f"[kronos] model loaded; embedding_dim={embed_dim} precision={precision}")

    rows_meta: list[dict] = []
    feats: list[np.ndarray] = []
    batch_imgs: list[torch.Tensor] = []
    batch_markers: list[int] = []
    batch_meta: list[dict] = []

    def flush():
        nonlocal batch_imgs, batch_markers, batch_meta
        if not batch_imgs:
            return
        # [B, 1, S, S]: one marker channel per tile.
        x = torch.stack(batch_imgs).unsqueeze(1).to(cfg.device)
        ids = [torch.tensor([m], device=cfg.device) for m in batch_markers]
        with torch.autocast(device_type="cuda", dtype=precision):
            _cls, marker_feats, _tokens = model(x, marker_ids=ids)
        emb = marker_feats[:, 0].float().cpu().numpy()      # [B, embed_dim]
        feats.append(emb)
        rows_meta.extend(batch_meta)
        batch_imgs, batch_markers, batch_meta = [], [], []

    for _, r in pairs.iterrows():
        try:
            tile = _load_protein_tile(r["crop_path"], cfg.kronos_input_size)
        except Exception as e:
            print(f"[kronos] skip {r['crop_path']}: {e}")
            continue
        batch_imgs.append(tile)
        batch_markers.append(marker_token_id(marker_map, str(r["channel"])))
        batch_meta.append({"cell_id": r["cell_id"], "channel": r["channel"]})
        if len(batch_imgs) >= cfg.kronos_batch_size:
            flush()
            if len(rows_meta) % 10_000 < cfg.kronos_batch_size:
                print(f"[kronos] embedded {len(rows_meta)} tiles", flush=True)
    flush()

    X = np.concatenate(feats) if feats else np.zeros((0, embed_dim), np.float32)
    df = pd.concat([
        pd.DataFrame(rows_meta),
        pd.DataFrame(X, columns=[f"kronos_{i}" for i in range(X.shape[1])]),
    ], axis=1)
    df.to_parquet(out_path, index=False)
    print(f"[kronos] wrote {len(df)} rows x {X.shape[1]} dims -> {out_path}")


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
    print(f"[kronos] embedding {len(pairs)} (cell,channel) tiles")
    embed_pairs(cfg, pairs, cfg.out(cfg.kronos_embeddings_file))


if __name__ == "__main__":
    main()
