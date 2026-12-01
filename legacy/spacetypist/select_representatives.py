"""Step 3a – Select representative images (medoids) per (channel, cluster).

For each cluster, finds the config.n_reps cells whose L2-normalised embeddings
are closest to the cluster centroid.  These representative images are passed to
the VLM in the next step.

Output: <out_dir>/representatives.parquet
    channel | cluster_id | n_cells | rep_paths   (JSON-encoded list of file paths)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from .config import Config

_REPS_FILE_TEMPLATE = "representatives_res{res}.parquet"
REPS_FILE = "representatives.parquet"   # legacy default
_EMB_PREFIX = "emb_"


def _reps_filename(config: Config) -> str:
    res = config.leiden_resolution
    res_str = str(int(res)) if res == int(res) else str(res)
    return _REPS_FILE_TEMPLATE.format(res=res_str)


def select_representatives(
    emb_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """
    For each (channel, cluster_id) pick config.n_reps images closest to the centroid.

    Special case — HDBSCAN noise cluster (cluster_id == -1):
        Randomly sample up to n_reps*2 images.  These are passed to the VLM but
        labelled NOISE by default unless the VLM disagrees with confidence >= 0.75.

    Saves to <out_dir>/representatives.parquet and returns the DataFrame.
    """
    fname = _reps_filename(config)
    out_path = config.out(fname)
    global REPS_FILE
    REPS_FILE = fname
    if out_path.exists():
        print(f"[select] {out_path} exists — loading  (leiden_resolution={config.leiden_resolution}).")
        return pd.read_parquet(out_path)

    ecols = [c for c in emb_df.columns if c.startswith(_EMB_PREFIX)]

    # Merge cluster labels back onto embeddings (image_path lives in emb_df)
    merged = cluster_df[["cell_id", "channel", "cluster_id"]].merge(
        emb_df[["cell_id", "channel", "image_path"] + ecols],
        on=["cell_id", "channel"],
        how="left",
    )

    records: list[dict] = []
    for (channel, cluster_id), grp in merged.groupby(["channel", "cluster_id"]):
        n_cells = len(grp)
        X = grp[ecols].values.astype(np.float32)
        paths = grp["image_path"].tolist()

        if cluster_id == -1:
            # HDBSCAN noise bucket: random sample
            n_sample = min(config.n_reps * 2, n_cells)
            idx = np.random.choice(n_cells, size=n_sample, replace=False).tolist()
        else:
            X_norm = normalize(X)
            centroid = X_norm.mean(axis=0)
            # Re-normalise centroid so distances are consistent
            centroid /= np.linalg.norm(centroid) + 1e-8
            dists = np.linalg.norm(X_norm - centroid[np.newaxis, :], axis=1)
            idx = np.argsort(dists)[: config.n_reps].tolist()

        # Only keep paths that actually exist on disk
        rep_paths = [paths[i] for i in idx if Path(paths[i]).exists()]

        records.append(
            {
                "channel": channel,
                "cluster_id": int(cluster_id),
                "n_cells": n_cells,
                "rep_paths": json.dumps(rep_paths),
                "is_noise_cluster": cluster_id == -1,
            }
        )

    reps_df = pd.DataFrame(records)
    reps_df.to_parquet(out_path, index=False)
    print(f"[select] saved {len(reps_df)} cluster entries → {out_path}")
    return reps_df
