"""Step 5 — propagate centroid calls to neighbours and build the final matrix.

Combines two sources of SIGNAL/NOISE evidence:
  * GMM pre-filter (Step 2): cells below the background threshold are NOISE.
  * VLM centroid calls (Step 4c): propagated to every cell assigned to that
    centroid in the kNN neighbourhood (Step 4b).

A cell-channel is SIGNAL only if it passed the GMM filter AND its centroid was
called SIGNAL by the VLM.  Everything else is NOISE.

Outputs:
  * ``results.parquet`` / ``results.csv`` — long: cell_id | channel | call | source
  * ``signal_noise_matrix.csv`` — wide pivot cell_id × channel of SIGNAL/NOISE
    (drop-in compatible with the clustering comparison notebook).
"""
from __future__ import annotations

import pandas as pd

from .config import Config

RESULTS_PARQUET = "results.parquet"
RESULTS_CSV = "results.csv"
MATRIX_CSV = "signal_noise_matrix.csv"


def propagate_labels(
    gmm_calls: pd.DataFrame,
    neighbors: pd.DataFrame,
    centroid_calls: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Merge GMM + neighbourhood + centroid calls into a final per-cell matrix."""
    # Propagate centroid call to each cell via its assigned centroid.
    prop = neighbors.merge(
        centroid_calls[["channel", "centroid_id", "call", "reasoning"]],
        on=["channel", "centroid_id"], how="left",
    )
    prop = prop.rename(columns={"call": "vlm_call"})

    # Start from the full GMM table (every cell × channel).
    res = gmm_calls[["cell_id", "channel", "first_call"]].merge(
        prop[["cell_id", "channel", "vlm_call", "reasoning"]],
        on=["cell_id", "channel"], how="left",
    )

    def final_call(row) -> str:
        if row["first_call"] != "POTENTIAL_SIGNAL":
            return "NOISE"                      # filtered by GMM
        if row["vlm_call"] == "SIGNAL":
            return "SIGNAL"
        return "NOISE"                          # VLM said NOISE, or not imaged

    res["call"] = res.apply(final_call, axis=1)
    res["source"] = res.apply(
        lambda r: "gmm" if r["first_call"] != "POTENTIAL_SIGNAL" else "vlm", axis=1)

    res.to_parquet(config.out(RESULTS_PARQUET), index=False)
    res.to_csv(config.out(RESULTS_CSV), index=False)

    matrix = res.pivot(index="cell_id", columns="channel", values="call")
    matrix.to_csv(config.out(MATRIX_CSV))

    n_sig = int((res["call"] == "SIGNAL").sum())
    print(f"[propagate] SIGNAL={n_sig:,}  NOISE={len(res) - n_sig:,}  "
          f"({n_sig / len(res):.1%} signal)")
    print(f"[propagate] wrote {MATRIX_CSV} ({matrix.shape[0]:,} cells × {matrix.shape[1]} channels)")
    return res
