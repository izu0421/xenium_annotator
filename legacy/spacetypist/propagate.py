"""Step 4 – Propagate cluster-level SIGNAL/NOISE calls to every (cell, channel) pair.

Joins clusters.parquet with cluster_calls.parquet on (channel, cluster_id).

Output: <out_dir>/results.parquet  +  <out_dir>/results.csv
    cell_id | channel | cluster_id | call | reasoning | umap_x | umap_y
"""
from __future__ import annotations

import pandas as pd

from .config import Config

RESULTS_FILE = "results.parquet"


def propagate_labels(
    cluster_df: pd.DataFrame,
    calls_df: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """
    Left-join cluster assignments with per-cluster VLM calls.
    Every (cell_id, channel) row inherits its cluster's call and confidence.
    Saves results.parquet and results.csv; returns the DataFrame.
    """
    out_path = config.out(RESULTS_FILE)
    if out_path.exists():
        print(f"[propagate] {out_path} exists — loading.")
        return pd.read_parquet(out_path)

    results = cluster_df[
        ["cell_id", "channel", "cluster_id", "umap_x", "umap_y"]
    ].merge(
        calls_df[["channel", "cluster_id", "call", "reasoning"]],
        on=["channel", "cluster_id"],
        how="left",
    )

    # Defensive fill for any unmapped rows (shouldn't occur in practice)
    results["call"] = results["call"].fillna("NOISE")
    results["reasoning"] = results["reasoning"].fillna("unmapped cluster")

    results.to_parquet(out_path, index=False)
    csv_path = config.out("results.csv")
    results.to_csv(csv_path, index=False)

    # Wide matrix: rows = cell_id, columns = channel, values = SIGNAL/NOISE
    matrix = results.pivot_table(
        index="cell_id", columns="channel", values="call", aggfunc="first"
    )
    matrix.columns.name = None
    matrix.index.name = "cell_id"
    matrix_path = config.out("signal_noise_matrix.csv")
    matrix.to_csv(matrix_path)

    n_signal = (results["call"] == "SIGNAL").sum()
    n_noise = (results["call"] == "NOISE").sum()
    n = len(results)
    print(
        f"[propagate] {n} rows  —  "
        f"SIGNAL={n_signal} ({100*n_signal/n:.1f}%)  "
        f"NOISE={n_noise} ({100*n_noise/n:.1f}%)"
    )
    print(f"[propagate] saved → {out_path}  +  {csv_path}  +  {matrix_path}")
    return results
