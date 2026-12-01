"""Step 2 – Cluster cells per channel based on SubCell embeddings.

For each protein channel independently:
  1. L2-normalise the embedding vectors.
  2. Build a kNN graph and run Leiden community detection.
  3. Compute a 2-D UMAP projection for visualisation.

Output: <out_dir>/clusters.parquet
    cell_id | channel | image_path | cluster_id | umap_x | umap_y
"""
from __future__ import annotations

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from tqdm import tqdm

from .config import Config

_CLUSTER_FILE_TEMPLATE = "clusters_res{res}.parquet"
CLUSTER_FILE = "clusters.parquet"   # legacy / default name (resolution=1.0)
_EMB_PREFIX = "emb_"


def _cluster_filename(config: Config) -> str:
    """Return a resolution-specific filename so cached results don't collide."""
    res = config.leiden_resolution
    # Use integer form if it's a whole number (e.g. 1.0 → "1", 2.5 → "2.5")
    res_str = str(int(res)) if res == int(res) else str(res)
    return _CLUSTER_FILE_TEMPLATE.format(res=res_str)


def _emb_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(_EMB_PREFIX)]


def _cluster(X_norm: np.ndarray, config: Config) -> np.ndarray:
    """Return integer cluster labels via Leiden on a kNN graph."""
    n = len(X_norm)
    k = min(config.leiden_n_neighbors, n - 1)
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(X_norm)
    A = nn.kneighbors_graph(mode="connectivity")
    # symmetrise
    A = ((A + A.T) > 0).astype(float)
    sources, targets = A.nonzero()
    G = ig.Graph(n=n, edges=list(zip(sources.tolist(), targets.tolist())), directed=False)
    G.simplify()
    partition = la.find_partition(
        G,
        la.RBConfigurationVertexPartition,
        resolution_parameter=config.leiden_resolution,
        seed=42,
    )
    return np.array(partition.membership)


def _umap_2d(X_norm: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Return (umap_x, umap_y) for visualisation only (not used for clustering)."""
    n = len(X_norm)
    if n < 4:
        return np.zeros(n), np.zeros(n)
    n_neighbors = min(config.umap_n_neighbors, n - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=config.umap_min_dist,
        random_state=42,
        low_memory=True,
    )
    xy = reducer.fit_transform(X_norm)
    return xy[:, 0], xy[:, 1]


def cluster_per_channel(emb_df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Cluster each channel independently and compute UMAP 2-D projections.
    Saves to <out_dir>/clusters_res{resolution}.parquet.
    If the file already exists for this resolution, loads and returns it.
    """
    fname = _cluster_filename(config)
    out_path = config.out(fname)
    # Update the module-level CLUSTER_FILE so downstream stages can find it
    global CLUSTER_FILE
    CLUSTER_FILE = fname
    if out_path.exists():
        print(f"[cluster] {out_path} exists — loading  (leiden_resolution={config.leiden_resolution}).")
        return pd.read_parquet(out_path)

    ecols = _emb_cols(emb_df)
    channels = sorted(emb_df["channel"].unique())
    parts: list[pd.DataFrame] = []

    for ch in tqdm(channels, desc="[cluster]"):
        sub = emb_df[emb_df["channel"] == ch].copy().reset_index(drop=True)
        X = sub[ecols].values.astype(np.float32)
        X_norm = normalize(X)

        labels = _cluster(X_norm, config)
        ux, uy = _umap_2d(X_norm, config)

        sub["cluster_id"] = labels
        sub["umap_x"] = ux
        sub["umap_y"] = uy
        parts.append(
            sub[["cell_id", "channel", "image_path", "cluster_id", "umap_x", "umap_y"]]
        )

    cluster_df = pd.concat(parts, ignore_index=True)
    cluster_df.to_parquet(out_path, index=False)

    n_clusters_total = cluster_df.groupby("channel")["cluster_id"].nunique()
    print(
        f"[cluster] leiden_resolution={config.leiden_resolution}  "
        f"→ {n_clusters_total.mean():.1f} clusters/channel on average "
        f"(min={n_clusters_total.min()}, max={n_clusters_total.max()})"
    )
    print(f"[cluster] saved {len(cluster_df)} rows → {out_path}")
    return cluster_df
