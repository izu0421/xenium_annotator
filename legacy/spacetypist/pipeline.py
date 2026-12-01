"""End-to-end pipeline runner for spacetypist.

Usage (full run):
    cd /home/yzy21/yy
    micromamba run -n gemma python -m spacetypist.pipeline \\
        --master-sheet space_agent/dt_out/dl_dataset/master_sheet.csv \\
        --dataset-root space_agent/dt_out/dl_dataset \\
        --out-dir      spacetypist_out

Usage (single stage, e.g. re-run VLM only):
    python -m spacetypist.pipeline --stage vlm [... other flags ...]

Usage (subset of channels for a quick test):
    python -m spacetypist.pipeline --channels CD8A CD4 CD3E --n-clusters 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .config import Config
from .embed import embed_dataset, EMB_FILE
from .cluster import cluster_per_channel, _cluster_filename
from .select_representatives import select_representatives, _reps_filename
from .vlm import classify_all_clusters, smoke_compare, CALLS_FILE
from .propagate import propagate_labels


STAGES = ("embed", "cluster", "select", "vlm", "propagate", "smoke")


def _parse_args() -> tuple[Config, str]:
    p = argparse.ArgumentParser(
        description="spacetypist — cluster-then-VLM signal/noise for Xenium proteomics"
    )
    p.add_argument(
        "--master-sheet", default="dt_out/dl_dataset/master_sheet.csv",
        help="Path to master_sheet.csv"
    )
    p.add_argument(
        "--dataset-root", default="dt_out/dl_dataset",
        help="Root directory that image paths in master_sheet are relative to"
    )
    p.add_argument("--out-dir", default="spacetypist_out")
    p.add_argument(
        "--subcell-hf-model", default="facebook/vit-mae-base",
        help="HuggingFace model ID for the SubCell-style ViT-MAE encoder"
    )
    p.add_argument(
        "--subcell-checkpoint",
        default="/home/yzy21/yy/huggingface/subcell/DNA-Protein_MAE-CellS-ProtS-Pool.pth",
        help="Path to SubCell .pth checkpoint (set to empty string to use HF fallback)"
    )
    p.add_argument("--cache-dir", default="/home/yzy21/yy/huggingface")
    p.add_argument("--embed-batch-size", type=int, default=64)
    p.add_argument(
        "--image-size", type=int, default=448,
        help="Resize images to this size before embedding (448 for SubCell, 224 for ViT-B/16 fallback)"
    )
    p.add_argument(
        "--leiden-resolution", type=float, default=1.0,
        help="Leiden resolution parameter (higher → more clusters)"
    )
    p.add_argument("--n-reps", type=int, default=3,
                   help="Representative images per cluster passed to VLM")
    p.add_argument("--vlm-model", default="google/gemma-4-31b-it")
    p.add_argument(
        "--claude-api-key", default="",
        help="Anthropic API key — required when --vlm-model is a claude-* model"
    )
    p.add_argument(
        "--channels", nargs="*", default=[],

        help="Restrict to specific channels (e.g. --channels CD8A CD4); "
             "empty = all protein channels"
    )
    p.add_argument(
        "--max-cells", type=int, default=0,
        help="Limit to first N cells (0 = no limit; useful for smoke tests)"
    )
    p.add_argument(
        "--smoke-n", type=int, default=3,
        help="Number of clusters to compare in the smoke stage (Gemma vs Claude)"
    )
    p.add_argument(
        "--claude-model", default="claude-opus-4-5",
        help="Claude model used for the smoke compare stage"
    )
    p.add_argument(
        "--stage", default="all",
        choices=["all"] + list(STAGES),
        help="Run a single stage (all preceding stages must already be complete)"
    )

    args = p.parse_args()

    cfg = Config(
        master_sheet=Path(args.master_sheet),
        dataset_root=Path(args.dataset_root),
        out_dir=Path(args.out_dir),
        subcell_hf_model=args.subcell_hf_model,
        subcell_checkpoint=args.subcell_checkpoint,
        cache_dir=args.cache_dir,
        embed_batch_size=args.embed_batch_size,
        image_size=args.image_size,
        leiden_resolution=args.leiden_resolution,
        n_reps=args.n_reps,
        vlm_model=args.vlm_model,
        claude_api_key=args.claude_api_key,
        channels=args.channels or [],
        max_cells=args.max_cells,
        smoke_n=args.smoke_n,
        claude_model=args.claude_model,
    )
    return cfg, args.stage


def _load(cfg: Config, filename: str) -> pd.DataFrame:
    path = cfg.out(filename)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the preceding stage first, or use --stage all."
        )
    return pd.read_parquet(path)


def run(cfg: Config, stage: str = "all") -> None:
    """Execute the requested stage(s) in order."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    run_all = stage == "all"

    # ── embed ──────────────────────────────────────────────────────────────
    emb_df: pd.DataFrame | None = None
    if run_all or stage == "embed":
        emb_df = embed_dataset(cfg)
    if stage == "embed":
        return

    # ── cluster ────────────────────────────────────────────────────────────
    cluster_df: pd.DataFrame | None = None
    if run_all or stage == "cluster":
        if emb_df is None:
            emb_df = _load(cfg, EMB_FILE)
        cluster_df = cluster_per_channel(emb_df, cfg)
    if stage == "cluster":
        return

    # ── select ─────────────────────────────────────────────────────────────
    reps_df: pd.DataFrame | None = None
    if run_all or stage == "select":
        if emb_df is None:
            emb_df = _load(cfg, EMB_FILE)
        if cluster_df is None:
            cluster_df = _load(cfg, _cluster_filename(cfg))
        reps_df = select_representatives(emb_df, cluster_df, cfg)
    if stage == "select":
        return

    # ── vlm ────────────────────────────────────────────────────────────────
    calls_df: pd.DataFrame | None = None
    if run_all or stage == "vlm":
        if reps_df is None:
            reps_df = _load(cfg, _reps_filename(cfg))
        calls_df = classify_all_clusters(reps_df, cfg)
    if stage == "vlm":
        return

    # ── propagate ──────────────────────────────────────────────────────────
    if run_all or stage == "propagate":
        if cluster_df is None:
            cluster_df = _load(cfg, _cluster_filename(cfg))
        if calls_df is None:
            calls_df = _load(cfg, CALLS_FILE)
        propagate_labels(cluster_df, calls_df, cfg)

    # ── smoke (Gemma vs Claude comparison on the same N clusters) ──────────
    if stage == "smoke":
        import dataclasses
        import os
        if reps_df is None:
            reps_df = _load(cfg, _reps_filename(cfg))
        # Gemma config: use --vlm-model as-is
        gemma_cfg = cfg
        # Claude config: replace vlm_model with --claude-model
        claude_cfg = dataclasses.replace(cfg, vlm_model=cfg.claude_model)
        # Support CLAUDE_ONLY=1 to skip Gemma (saves GPU memory)
        claude_only = os.environ.get("CLAUDE_ONLY", "0") == "1"
        smoke_compare(reps_df, gemma_config=gemma_cfg, claude_config=claude_cfg, n=cfg.smoke_n, claude_only=claude_only)


if __name__ == "__main__":
    cfg, stage = _parse_args()
    run(cfg, stage=stage)
