"""Paired dataset over cached KRONOS + scVI embedding tables.

Each example is one ``(cell_id, channel)`` pair:
  * **stain view**:  KRONOS embedding of that cell's protein-channel tile
  * **GEX view**:    scVI latent of that cell (shared across its channels)

Everything is precomputed, so this is just parquet joins + tensor slicing.
Split is by ``cell_id`` (consistent with v1 — no cell leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import Config


def load_embedding_tables(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    kro = pd.read_parquet(cfg.out(cfg.image_embeddings_file))
    scv = pd.read_parquet(cfg.out(cfg.scvi_embeddings_file))
    return kro, scv


def _image_cols(df: pd.DataFrame) -> list[str]:
    """Embedding columns for either backend (img_* from dinov2, kronos_*)."""
    cols = [c for c in df.columns if c.startswith("img_") or c.startswith("kronos_")]
    if not cols:
        raise ValueError("no image embedding columns (img_*/kronos_*) found")
    return cols


def split_by_cell(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the KRONOS table (one row per pair) into train/val by cell_id."""
    train_path, val_path = cfg.out("train.parquet"), cfg.out("val.parquet")
    if train_path.exists() and val_path.exists():
        return pd.read_parquet(train_path), pd.read_parquet(val_path)

    kro, scv = load_embedding_tables(cfg)
    scv_cells = set(scv["cell_id"])
    idx = kro[["cell_id", "channel"]].copy()
    idx = idx[idx["cell_id"].isin(scv_cells)].reset_index(drop=True)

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


class PerCellDataset(Dataset):
    """Yields one item per cell: its full multi-channel stain panel plus the
    shared scVI vector — ``(kronos_vecs [C, Dk], channel_idx [C], scvi_vec [Ds])``.

    Aligning each channel independently to the same RNA target (the earlier
    approach) asks a single, often marker-negative crop to identify one
    specific cell on its own — for a lineage-restricted marker (e.g. CD8A),
    most cells are negative and their crops are close to indistinguishable
    background. Grouping by cell lets the model fuse the whole panel (which
    markers are on vs off) before cross-modal alignment.
    """

    def __init__(self, pairs: pd.DataFrame, cfg: Config):
        kro, scv = load_embedding_tables(cfg)

        kro_cols = _image_cols(kro)
        scv_cols = [c for c in scv.columns if c.startswith("scvi_")]
        self.kronos_dim = len(kro_cols)
        self.scvi_dim = len(scv_cols)

        # Channel vocabulary for the learned marker embedding.
        self.channel_vocab = {c: i for i, c in enumerate(sorted(kro["channel"].astype(str).unique()))}
        self.idx_to_channel = {i: c for c, i in self.channel_vocab.items()}

        # Vectorised join of every pair row to its KRONOS vector, then split
        # by cell_id into variable-length per-cell groups (fast: one big
        # fancy-index + np.split, no per-cell pandas lookups).
        kro = kro.set_index(["cell_id", "channel"])
        keys = list(zip(pairs["cell_id"], pairs["channel"]))
        kro_mat = kro.loc[keys, kro_cols].to_numpy(np.float32)
        chan_idx_all = np.array(
            [self.channel_vocab.get(str(c), 0) for c in pairs["channel"]], dtype=np.int64)
        cell_id_all = pairs["cell_id"].to_numpy()

        order = np.argsort(cell_id_all, kind="stable")
        unique_cells, counts = np.unique(cell_id_all[order], return_counts=True)
        splits = np.cumsum(counts)[:-1]
        kro_groups = np.split(kro_mat[order], splits)
        chan_groups = np.split(chan_idx_all[order], splits)

        self.cell_ids = unique_cells.tolist()
        self._kro_by_cell = [torch.from_numpy(g) for g in kro_groups]
        self._chan_idx_by_cell = [torch.from_numpy(g) for g in chan_groups]

        scv = scv.set_index("cell_id")
        self._scv = torch.from_numpy(
            scv.loc[self.cell_ids, scv_cols].to_numpy(np.float32))

    def __len__(self) -> int:
        return len(self.cell_ids)

    def __getitem__(self, i: int):
        return self._kro_by_cell[i], self._chan_idx_by_cell[i], self._scv[i]


def collate_per_cell(batch):
    """Pad each cell's variable-length channel set to the batch max."""
    kros, chans, scvs = zip(*batch)
    B, C, Dk = len(kros), max(k.shape[0] for k in kros), kros[0].shape[1]
    kro_pad = torch.zeros(B, C, Dk)
    chan_pad = torch.zeros(B, C, dtype=torch.long)
    mask = torch.zeros(B, C, dtype=torch.bool)
    for i, (k, c) in enumerate(zip(kros, chans)):
        n = k.shape[0]
        kro_pad[i, :n] = k
        chan_pad[i, :n] = c
        mask[i, :n] = True
    return kro_pad, chan_pad, mask, torch.stack(scvs)


def make_loader(pairs: pd.DataFrame, cfg: Config, shuffle: bool) -> DataLoader:
    ds = PerCellDataset(pairs, cfg)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle,
        num_workers=cfg.num_workers, collate_fn=collate_per_cell,
        pin_memory=True, drop_last=shuffle,
        persistent_workers=cfg.num_workers > 0,
    )


if __name__ == "__main__":
    cfg = Config(max_cells=256, num_workers=0, batch_size=8)
    train_df, val_df = split_by_cell(cfg)
    ds = PerCellDataset(train_df, cfg)
    print(f"[data] train: {len(ds)} cells kronos_dim={ds.kronos_dim} scvi_dim={ds.scvi_dim}")
    loader = make_loader(train_df, cfg, shuffle=True)
    k, ch, mask, s = next(iter(loader))
    print(f"[data] batch kronos={tuple(k.shape)} mask={tuple(mask.shape)} "
          f"scvi={tuple(s.shape)} channels_per_cell={mask.sum(1)[:5].tolist()}")
    print("OK")
