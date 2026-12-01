"""Compute global per-marker intensity normalisation stats for embed_dinov2.py.

The previous pipeline max-normalised each crop *independently* (`t / t.amax()`),
which throws away absolute intensity — the signal that should correlate with
protein abundance / gene expression.

Raw crops are mostly uniform background (~constant offset) with a small
bright foreground region, so pooling raw pixels across crops would just
measure the background floor. Instead, for each crop we take a per-crop
foreground summary (the crop's own 99th-percentile pixel value in log1p
space, i.e. "how bright does this cell get") and then compute *dataset-wide*
[low, high] bounds from the distribution of that summary across crops. Every
crop is then clipped/rescaled with the same fixed bounds, so a genuinely
brighter cell still ends up brighter than a dim one after normalisation.

Usage:
    python norm_stats.py             # writes out/norm_stats.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tifffile

from config import Config

_FOREGROUND_PCTL = 99.0  # per-crop summary: this percentile of its own pixels


def _crop_summaries(paths: list[str]):
    dapi_summ, prot_summ = [], []
    for p in paths:
        try:
            arr = tifffile.imread(p)
        except Exception:
            continue
        if arr.ndim == 2:
            arr = arr[None]
        dapi = np.log1p(arr[0].astype(np.float32))
        prot = np.log1p(arr[1].astype(np.float32)) if arr.shape[0] > 1 else dapi
        dapi_summ.append(np.percentile(dapi, _FOREGROUND_PCTL))
        prot_summ.append(np.percentile(prot, _FOREGROUND_PCTL))
    return np.array(dapi_summ), np.array(prot_summ)


def compute_stats(cfg: Config) -> dict:
    pairs = pd.read_parquet(cfg.pairs_index_path())
    rng = np.random.default_rng(cfg.subset_seed)
    stats: dict[str, dict[str, float]] = {}
    for channel, grp in pairs.groupby("channel"):
        paths = grp["crop_path"].tolist()
        n = min(cfg.norm_sample_per_channel, len(paths))
        sample = rng.choice(paths, size=n, replace=False)
        dapi_summ, prot_summ = _crop_summaries(list(sample))
        dapi_lo, dapi_hi = np.percentile(dapi_summ, [cfg.norm_clip_lo, cfg.norm_clip_hi])
        prot_lo, prot_hi = np.percentile(prot_summ, [cfg.norm_clip_lo, cfg.norm_clip_hi])
        stats[channel] = {
            "dapi_lo": float(dapi_lo), "dapi_hi": float(dapi_hi),
            "prot_lo": float(prot_lo), "prot_hi": float(prot_hi),
            "n_crops": int(n),
        }
        print(f"[norm_stats] {channel:10s} n={n:5d} "
              f"dapi=[{dapi_lo:.3f},{dapi_hi:.3f}] prot=[{prot_lo:.3f},{prot_hi:.3f}]",
              flush=True)
    return stats


def main() -> None:
    cfg = Config()
    stats = compute_stats(cfg)
    out_path = cfg.out(cfg.norm_stats_file)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[norm_stats] wrote {out_path}")


if __name__ == "__main__":
    main()
