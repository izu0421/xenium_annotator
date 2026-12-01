"""Step 4b — per-channel neighbourhood grouping and centroid selection.

Within each channel we group the L2-normalised SubCell embeddings into
neighbourhoods, each represented by its **medoid** — the member whose embedding
is closest (smallest total L2 distance) to the others — so the image shown to the
VLM is the most central, representative cell.  The VLM is queried once per medoid
(Step 4c) and its SIGNAL/NOISE call is propagated to every member (Step 5).

Two grouping methods (``config.knn_method``):

* ``"kmeans"`` (default) — MiniBatchKMeans with
  ``n_clusters = ceil(n_cells / neighbourhood_size)``.  This gives a **direct dial
  on the number of VLM calls** (≈ ``n_cells / neighbourhood_size``) and produces
  balanced neighbourhoods with no singletons.
* ``"setcover"`` (legacy) — greedy kNN set-cover.  Correct but fragments badly:
  processing cells in arbitrary order leaves leftovers stranded in already-covered
  regions, so neighbourhoods average ~5 members even at k=30 (with ~28 % singletons)
  → roughly one VLM call per 5 cells instead of the intended n/k.

Outputs:
  * ``neighbors.parquet`` — cell_id | channel | centroid_id (assigned neighbourhood)
  * ``centroids.parquet`` — channel | centroid_id | centroid_cell | crop_path | n_members
    (``centroid_cell`` / ``crop_path`` refer to the neighbourhood medoid)
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from .config import Config

NEIGHBORS_FILE = "neighbors.parquet"
CENTROIDS_FILE = "centroids.parquet"
CKPT_DIR = "knn_ckpt"      # per-channel checkpoints so a kill can resume


def _emb_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("emb_")]


# Above this neighbourhood size, use the centroid-nearest approximation instead
# of exact pairwise distances.  Leiden communities can hold tens of thousands of
# cells, and exact medoid is O(m^2 * d) in time; centroid-nearest is O(m * d) and
# an excellent medoid proxy for compact clusters.
_MEDOID_EXACT_MAX = 2000


def _medoid(member_rows: np.ndarray, X: np.ndarray) -> int:
    """Return the member row index whose embedding minimises total L2 distance
    to the other members of the neighbourhood (the medoid).

    ``X`` is the L2-normalised embedding matrix; ``member_rows`` indexes into it.

    Memory-safe: never materialises the ``m x m x d`` pairwise-difference tensor
    (which for a 10k-cell Leiden community would need hundreds of GB).  For small
    neighbourhoods the exact medoid is computed in row chunks; for large ones the
    centroid-nearest member is used as a close proxy.
    """
    m = len(member_rows)
    if m == 1:
        return int(member_rows[0])
    pts = X[member_rows]

    if m > _MEDOID_EXACT_MAX:
        # Centroid-nearest proxy: O(m * d) memory and time.
        centroid = pts.mean(axis=0, keepdims=True)
        d = np.linalg.norm(pts - centroid, axis=1)
        return int(member_rows[int(np.argmin(d))])

    # Exact: total L2 distance from each member to all others, computed in row
    # chunks so peak memory is O(chunk * m) rather than O(m * m * d).
    total = np.zeros(m, dtype=np.float64)
    chunk = 256
    for i in range(0, m, chunk):
        block = pts[i:i + chunk]                       # [c, d]
        d = np.linalg.norm(block[:, None, :] - pts[None, :, :], axis=-1)  # [c, m]
        total[i:i + chunk] = d.sum(axis=1)
    return int(member_rows[int(np.argmin(total))])


def _greedy_cover(knn_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy set cover over a kNN adjacency.

    ``knn_idx`` is [n, k] of neighbour row indices (including self at col 0).
    Returns ``(seeds, assignment)``:
      * seeds: rows chosen as neighbourhood seeds (claim their neighbours)
      * assignment: for each cell, the seed row it is assigned to

    Seeds only define the neighbourhood grouping; the representative image is
    later chosen as each neighbourhood's medoid (see ``_medoid``).
    """
    n = knn_idx.shape[0]
    covered = np.zeros(n, dtype=bool)
    assignment = np.full(n, -1, dtype=np.int64)
    seeds: list[int] = []

    # Process in a stable order; pick the first uncovered cell as a seed,
    # claim its (uncovered) neighbours.
    for c in range(n):
        if covered[c]:
            continue
        seeds.append(c)
        nbrs = knn_idx[c]
        newly = nbrs[~covered[nbrs]]
        assignment[newly] = c
        covered[newly] = True
        covered[c] = True
        assignment[c] = c
    return np.array(seeds, dtype=np.int64), assignment


def _kmeans_labels(X: np.ndarray, target_size: int, seed: int) -> np.ndarray:
    """Group rows of ``X`` into ~``n/target_size`` balanced clusters.

    Returns a per-row cluster label in ``[0, n_clusters)``.  Uses MiniBatchKMeans
    for scale (millions of rows), which sets a direct budget on the number of
    neighbourhoods (= VLM calls).
    """
    from sklearn.cluster import MiniBatchKMeans

    n = len(X)
    n_clusters = max(1, int(np.ceil(n / max(1, target_size))))
    if n_clusters >= n:                       # more clusters than points -> 1 each
        return np.arange(n, dtype=np.int64)
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed,
                         batch_size=max(1024, 10 * n_clusters), n_init=3,
                         max_iter=100)
    return km.fit_predict(X).astype(np.int64)


def _group_one_channel(grp: pd.DataFrame, cols: list[str], method: str,
                       config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group a single channel's cells into neighbourhoods and pick medoids.

    Returns ``(neighbors_df, centroids_df)`` for this channel only.
    """
    channel = grp["channel"].iloc[0]
    grp = grp.reset_index(drop=True)
    X = grp[cols].to_numpy(dtype=np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    if method == "kmeans":
        # Budget-controlled grouping: ~n/neighbourhood_size balanced clusters.
        labels = _kmeans_labels(X, config.neighbourhood_size, config.knn_seed)
    else:
        # Legacy greedy kNN set-cover (fragments into tiny neighbourhoods).
        k = min(config.knn_k, len(grp))
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(X)
        knn_idx = nn.kneighbors(X, return_distance=False)   # [n, k], self at col 0
        seeds, assignment = _greedy_cover(knn_idx)
        seed_to_label = {int(c): i for i, c in enumerate(seeds)}
        labels = np.array([seed_to_label[int(a)] for a in assignment])

    # Relabel to a contiguous 0..C-1 range (kmeans may leave empty ids).
    uniq = np.unique(labels)
    remap = {int(u): i for i, u in enumerate(uniq)}
    labels = np.array([remap[int(a)] for a in labels])

    nb_df = pd.DataFrame({
        "cell_id": grp["cell_id"].to_numpy(),
        "channel": channel,
        "centroid_id": labels,
    })

    ct_records = []
    for lab in range(len(uniq)):
        member_rows = np.where(labels == lab)[0]
        medoid_row = _medoid(member_rows, X)
        ct_records.append({
            "channel": channel,
            "centroid_id": lab,
            "centroid_cell": grp.loc[medoid_row, "cell_id"],
            "crop_path": grp.loc[medoid_row, "crop_path"],
            "n_members": int(len(member_rows)),
        })
    ct_df = pd.DataFrame(ct_records)

    print(f"  [knn] {channel}: {len(grp)} cells -> {len(uniq)} neighbourhoods "
          f"({method}, ~{len(grp)/max(1,len(uniq)):.0f}/nbhd)")
    return nb_df, ct_df


def build_neighborhoods(emb_df: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-channel neighbourhoods and pick each one's medoid.

    Each channel is checkpointed to ``knn_ckpt/`` as soon as it finishes, so a
    killed run resumes from the last completed channel instead of restarting from
    scratch.  Per-channel arrays are freed each iteration to keep memory flat.
    """
    nb_path = config.out(NEIGHBORS_FILE)
    ct_path = config.out(CENTROIDS_FILE)
    if nb_path.exists() and ct_path.exists():
        print(f"[knn] {nb_path} exists — loading.")
        return pd.read_parquet(nb_path), pd.read_parquet(ct_path)

    ckpt_dir = config.out(CKPT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cols = _emb_cols(emb_df)
    method = getattr(config, "knn_method", "kmeans")

    channels = list(dict.fromkeys(emb_df["channel"].tolist()))
    for channel in tqdm(channels, desc="[knn]"):
        nb_ck = ckpt_dir / f"neighbors_{channel}.parquet"
        ct_ck = ckpt_dir / f"centroids_{channel}.parquet"
        if nb_ck.exists() and ct_ck.exists():
            print(f"  [knn] {channel}: checkpoint exists — skipping.")
            continue

        grp = emb_df[emb_df["channel"] == channel]
        nb_df, ct_df = _group_one_channel(grp, cols, method, config)

        # Atomic-ish write: temp then rename, so a kill mid-write can't leave a
        # half-written checkpoint that would be mistaken for complete.
        nb_tmp, ct_tmp = nb_ck.with_suffix(".tmp"), ct_ck.with_suffix(".tmp")
        nb_df.to_parquet(nb_tmp, index=False)
        ct_df.to_parquet(ct_tmp, index=False)
        nb_tmp.rename(nb_ck)
        ct_tmp.rename(ct_ck)

        del grp, nb_df, ct_df
        gc.collect()

    # Stitch per-channel checkpoints into the final outputs.
    nb_parts, ct_parts = [], []
    for channel in channels:
        nb_parts.append(pd.read_parquet(ckpt_dir / f"neighbors_{channel}.parquet"))
        ct_parts.append(pd.read_parquet(ckpt_dir / f"centroids_{channel}.parquet"))
    neighbors = pd.concat(nb_parts, ignore_index=True)
    centroids_df = pd.concat(ct_parts, ignore_index=True)

    neighbors.to_parquet(nb_path, index=False)
    centroids_df.to_parquet(ct_path, index=False)
    print(f"[knn] {len(centroids_df)} medoid neighbourhoods across "
          f"{len(channels)} channels")
    return neighbors, centroids_df
