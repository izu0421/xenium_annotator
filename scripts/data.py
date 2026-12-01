"""Data pipeline for jepa — paired (protein/shape crop, RNA count) per cell.

Each training example is one ``(cell_id, channel)`` pair:
  * **image view**: the 2-channel ``[DAPI, protein]`` crop from the aaran crop
    cache (``../aaran/out/crops/<CHANNEL>/<cell_id>.tif``; page0=DAPI,
    page1=protein, page2=boundary — we use pages 0–1).
  * **RNA view**: that cell's full 405-gene ``Gene Expression`` vector from
    ``cell_feature_matrix.h5``, ``log1p``-normalised.
  * **channel name**: the protein marker (e.g. ``CD8A``) — fed to the image
    encoder so one model handles every channel.

We reuse ``aaran.data`` for the h5 layout and ``PROTEIN_TO_GENE`` mapping; we do
NOT re-crop (crops already exist) and we build our own pair index by globbing.

Splitting is **by cell_id** (a cell never appears in both train and val).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import Config, _ensure_aaran_importable

PAIRS_INDEX_FILE = "pairs_index.parquet"
RNA_CACHE_FILE = "rna_log1p.npz"


# ─── RNA counts (full 405-gene panel) ────────────────────────────────────────

def load_rna(cfg: Config) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load per-cell ``Gene Expression`` counts, ``log1p``-normalised.

    Returns ``(cell_ids [N], rna [N, G] float32, gene_names [G])``. Cached to
    ``out/rna_log1p.npz`` since the h5 decode is slow.
    """
    cache = cfg.out(RNA_CACHE_FILE)
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["cell_ids"], d["rna"], list(d["gene_names"])

    _ensure_aaran_importable(cfg.aaran_root)
    from aaran.data import GENE_FEATURE_TYPE, PROTEIN_TO_GENE

    h5_path = Path(cfg.dt_dir) / "cell_feature_matrix.h5"
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]], dtype=object)
        ftypes = np.array(
            [x.decode() for x in m["features"]["feature_type"][:]], dtype=object)
        full = sp.csc_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:]),
        )

    gene_rows = np.where(ftypes.astype(str) == GENE_FEATURE_TYPE)[0]
    gene_names_all = [str(n) for n in names[gene_rows]]

    if cfg.rna_use_full_panel:
        keep_rows = gene_rows
        gene_names = gene_names_all
    else:
        wanted = list(dict.fromkeys(PROTEIN_TO_GENE.values()))
        name_to_row = dict(zip(gene_names_all, gene_rows))
        keep = [(g, name_to_row[g]) for g in wanted if g in name_to_row]
        gene_names = [g for g, _ in keep]
        keep_rows = np.array([r for _, r in keep])

    # [genes, cells] -> [cells, genes]; densify (405 cols is fine at 465k rows).
    counts = full[keep_rows, :].T.toarray().astype(np.float32)
    rna = np.log1p(counts)

    np.savez_compressed(
        cache, cell_ids=barcodes, rna=rna, gene_names=np.array(gene_names, dtype=object))
    print(f"[data] cached RNA {rna.shape} -> {cache}")
    return barcodes, rna, gene_names


# ─── Pair index (glob the crop cache) ────────────────────────────────────────

def build_index(cfg: Config) -> pd.DataFrame:
    """Build/return the ``[cell_id, channel, crop_path]`` index of all crops."""
    out_path = cfg.out(PAIRS_INDEX_FILE)
    if out_path.exists():
        return pd.read_parquet(out_path)

    crop_root = Path(cfg.crop_dir)
    channels = cfg.channels or sorted(
        p.name for p in crop_root.iterdir() if p.is_dir())

    records: list[dict] = []
    for ch in channels:
        ch_dir = crop_root / ch
        if not ch_dir.is_dir():
            print(f"[data] channel dir missing: {ch_dir}; skipping")
            continue
        for tif in ch_dir.glob("*.tif"):
            records.append({"cell_id": tif.stem, "channel": ch, "crop_path": str(tif)})
    idx = pd.DataFrame(records)
    idx.to_parquet(out_path, index=False)
    print(f"[data] indexed {len(idx)} crops across {len(channels)} channels -> {out_path}")
    return idx


# ─── Split by cell ───────────────────────────────────────────────────────────

def split_by_cell(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the pair index into train/val **by cell_id** (no cell leakage).

    Only pairs whose ``cell_id`` has an RNA vector are kept. Optionally subsets
    to ``cfg.max_cells`` cells (smoke tests) using ``cfg.subset_seed``.
    """
    train_path, val_path = cfg.out("train.parquet"), cfg.out("val.parquet")
    if train_path.exists() and val_path.exists():
        return pd.read_parquet(train_path), pd.read_parquet(val_path)

    idx = build_index(cfg)
    cell_ids_rna, _, _ = load_rna(cfg)
    rna_set = set(cell_ids_rna.tolist())
    idx = idx[idx["cell_id"].isin(rna_set)].reset_index(drop=True)

    cells = np.array(sorted(idx["cell_id"].unique()))
    if cfg.max_cells and cfg.max_cells < len(cells):
        rng = np.random.default_rng(cfg.subset_seed)
        cells = rng.choice(cells, size=cfg.max_cells, replace=False)
        idx = idx[idx["cell_id"].isin(set(cells.tolist()))].reset_index(drop=True)

    rng = np.random.default_rng(cfg.split_seed)
    perm = rng.permutation(len(cells))
    n_val = max(1, int(len(cells) * cfg.val_frac))
    val_cells = set(cells[perm[:n_val]].tolist())

    is_val = idx["cell_id"].isin(val_cells)
    train_df = idx[~is_val].reset_index(drop=True)
    val_df = idx[is_val].reset_index(drop=True)
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    print(f"[data] split: {len(train_df)} train / {len(val_df)} val pairs "
          f"({len(cells) - n_val} / {n_val} cells)")
    return train_df, val_df


# ─── Dataset ─────────────────────────────────────────────────────────────────

class PairedCellDataset(Dataset):
    """Yields ``(image [2,S,S] float32, channel_name str, rna [G] float32)``."""

    def __init__(self, pairs: pd.DataFrame, cfg: Config):
        self.cfg = cfg
        self.size = cfg.image_size
        cell_ids, rna, gene_names = load_rna(cfg)
        self.gene_names = gene_names
        self._rna = rna
        self._row = {c: i for i, c in enumerate(cell_ids.tolist())}
        # Keep only pairs we can serve (defensive; split already filtered).
        mask = pairs["cell_id"].isin(self._row).to_numpy()
        self.pairs = pairs[mask].reset_index(drop=True)
        self.cell_idx = self.pairs["cell_id"].map(self._row).to_numpy()
        self.channels = self.pairs["channel"].tolist()
        self.paths = self.pairs["crop_path"].tolist()

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_image(self, path: str) -> torch.Tensor:
        arr = tifffile.imread(path)                      # [3, h, w] uint16
        if arr.ndim == 2:                               # defensive
            arr = arr[None]
        dapi = arr[0].astype(np.float32)
        prot = arr[1].astype(np.float32) if arr.shape[0] > 1 else dapi
        img = np.stack([dapi, prot], axis=0)            # [2, h, w]
        t = torch.from_numpy(img)[None]                 # [1,2,h,w]
        t = F.interpolate(t, size=(self.size, self.size),
                          mode="bilinear", align_corners=False)[0]
        # Per-channel normalise to [0,1] by max (robust-ish; log-scaled counts).
        t = torch.log1p(t)
        maxv = t.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (t / maxv).float()

    def __getitem__(self, i: int):
        img = self._load_image(self.paths[i])
        rna = torch.from_numpy(self._rna[self.cell_idx[i]]).float()
        return img, self.channels[i], rna


def collate(batch):
    imgs, channels, rnas = zip(*batch)
    return torch.stack(imgs), list(channels), torch.stack(rnas)


def make_loader(pairs: pd.DataFrame, cfg: Config, shuffle: bool) -> DataLoader:
    ds = PairedCellDataset(pairs, cfg)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle,
        num_workers=cfg.num_workers, collate_fn=collate,
        pin_memory=True, drop_last=shuffle,
        persistent_workers=cfg.num_workers > 0,
    )


if __name__ == "__main__":
    # Smoke: build a small split and pull one batch.
    cfg = Config(max_cells=256, num_workers=0, batch_size=8)
    train_df, val_df = split_by_cell(cfg)
    ds = PairedCellDataset(train_df, cfg)
    print(f"[data] train dataset: {len(ds)} pairs; genes={len(ds.gene_names)}")
    loader = make_loader(train_df, cfg, shuffle=True)
    img, ch, rna = next(iter(loader))
    print(f"[data] batch image={tuple(img.shape)} rna={tuple(rna.shape)} "
          f"channels={ch[:3]}...")
    print(f"[data] image range [{img.min():.3f}, {img.max():.3f}] "
          f"rna range [{rna.min():.3f}, {rna.max():.3f}]")
    print("OK")
