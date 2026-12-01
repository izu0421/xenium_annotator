"""Step 6 — UMAP of SubCell embeddings coloured SIGNAL / NOISE.

Produces:
  * ``umap_all.png``         — every imaged cell-channel, coloured by final call
  * ``umap_<channel>.png``   — one panel per channel (optional, via per_channel)
  * ``umap_coords.parquet``  — cell_id | channel | umap_x | umap_y | call
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

UMAP_COORDS = "umap_coords.parquet"


def _emb_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("emb_")]


def make_umap(emb_df: pd.DataFrame, results: pd.DataFrame, config: Config,
              per_channel: bool = False) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    cols = _emb_cols(emb_df)
    X = emb_df[cols].to_numpy(dtype=np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean",
                        random_state=config.knn_seed)
    coords = reducer.fit_transform(X)

    coord_df = emb_df[["cell_id", "channel"]].copy()
    coord_df["umap_x"] = coords[:, 0]
    coord_df["umap_y"] = coords[:, 1]
    coord_df = coord_df.merge(
        results[["cell_id", "channel", "call"]], on=["cell_id", "channel"], how="left")
    coord_df["call"] = coord_df["call"].fillna("NOISE")
    coord_df.to_parquet(config.out(UMAP_COORDS), index=False)

    # global plot
    fig, ax = plt.subplots(figsize=(7, 6))
    for call, color in [("NOISE", "#bbbbbb"), ("SIGNAL", "#d62728")]:
        sub = coord_df[coord_df["call"] == call]
        ax.scatter(sub["umap_x"], sub["umap_y"], s=2, alpha=0.5, c=color, label=call,
                   linewidths=0)
    ax.legend(markerscale=4)
    ax.set_title("SubCell embedding UMAP — SIGNAL vs NOISE")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.out("umap_all.png"), dpi=110)
    plt.close(fig)
    print(f"[viz] wrote umap_all.png ({len(coord_df):,} points)")

    if per_channel:
        for ch, grp in coord_df.groupby("channel"):
            fig, ax = plt.subplots(figsize=(5, 4.5))
            for call, color in [("NOISE", "#bbbbbb"), ("SIGNAL", "#d62728")]:
                sub = grp[grp["call"] == call]
                ax.scatter(sub["umap_x"], sub["umap_y"], s=3, alpha=0.6, c=color,
                           label=call, linewidths=0)
            ax.legend(markerscale=3, fontsize=8)
            ax.set_title(f"{ch} — SIGNAL vs NOISE")
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(config.out(f"umap_{ch}.png"), dpi=100)
            plt.close(fig)
        print(f"[viz] wrote {coord_df['channel'].nunique()} per-channel UMAPs")

    return coord_df
