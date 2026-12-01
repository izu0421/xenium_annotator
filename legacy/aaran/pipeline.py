"""End-to-end pipeline runner for aaran.

Usage (full run with Gemma deciding GMM background peaks):
    cd /home/yzy21/yy
    micromamba run -n gemma python -m aaran.pipeline \\
        --dt-dir aaran/dt --out-dir aaran/out

Single stage (all preceding stages must already be complete):
    python -m aaran.pipeline --stage vlm

Quick smoke test (few cells, heuristic background, subset of channels):
    python -m aaran.pipeline --max-cells 2000 --channels CD8A CD3E --no-agent-gmm
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .gmm import run_gmm_prefilter
from .segment import make_crops
from .embed import embed_crops
from .knn import build_neighborhoods
from .vlm import classify_centroids
from .propagate import propagate_labels
from .visualize import make_umap
from .compare import build_comparison

STAGES = ("gmm", "segment", "embed", "knn", "vlm", "propagate", "viz", "compare")


def _parse_args() -> tuple[Config, str, bool, bool]:
    p = argparse.ArgumentParser(description="aaran — VLM-agent Xenium protein denoising")
    p.add_argument("--dt-dir", default="aaran/dt")
    p.add_argument("--out-dir", default="aaran/out")
    p.add_argument("--crop-dir", default="")
    p.add_argument("--vlm-model", default="google/gemma-4-31b-it")
    p.add_argument("--claude-api-key", default="")
    p.add_argument("--knn-k", type=int, default=30)
    p.add_argument("--pad-pct", type=float, default=0.20)
    p.add_argument("--gmm-max-components", type=int, default=3)
    p.add_argument("--gmm-log1p", action="store_true",
                   help="Fit the GMM on log1p(intensity) instead of raw intensity")
    p.add_argument("--gmm-bg-keep-prob", type=float, default=0.80,
                   help="Drop a cell only if P(background) >= this (coarse pre-filter; "
                        "0.5 = crossover; ~0.95 often unreachable -> threshold collapses to ~1)")
    p.add_argument("--channels", nargs="*", default=[])
    p.add_argument("--max-cells", type=int, default=0)
    p.add_argument("--no-agent-gmm", action="store_true",
                   help="Use lowest-mean heuristic for GMM background instead of the VLM")
    p.add_argument("--no-rag", action="store_true",
                   help="Disable RNA-anchored few-shot SIGNAL exemplars in the VLM call")
    p.add_argument("--rag-n-examples", type=int, default=3,
                   help="Number of RNA-anchored SIGNAL exemplars per channel")
    p.add_argument("--rag-mode", default="static",
                   choices=["static", "reference_bank"],
                   help="static = per-channel RNA-anchored SIGNAL exemplars; "
                        "reference_bank = query-adaptive SIGNAL+NOISE from a bank")
    p.add_argument("--bank-path", default="aaran/reference_bank/bank_v1.npz",
                   help="Reference bank .npz (for --rag-mode reference_bank)")
    p.add_argument("--bank-embedder", default="subcell",
                   choices=["subcell", "gemma"],
                   help="Embedder the bank was built with (query must match)")
    p.add_argument("--per-channel-umap", action="store_true")
    p.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    args = p.parse_args()

    cfg = Config(
        dt_dir=Path(args.dt_dir),
        out_dir=Path(args.out_dir),
        crop_dir=Path(args.crop_dir) if args.crop_dir else Path(args.out_dir) / "crops",
        vlm_model=args.vlm_model,
        claude_api_key=args.claude_api_key,
        knn_k=args.knn_k,
        pad_pct=args.pad_pct,
        gmm_max_components=args.gmm_max_components,
        gmm_log1p=args.gmm_log1p,
        gmm_bg_keep_prob=args.gmm_bg_keep_prob,
        rag_enabled=not args.no_rag,
        rag_n_examples=args.rag_n_examples,
        rag_mode=args.rag_mode,
        bank_path=Path(args.bank_path),
        bank_embedder=args.bank_embedder,
        channels=args.channels or [],
        max_cells=args.max_cells,
    )
    return cfg, args.stage, args.no_agent_gmm, args.per_channel_umap


def _attach_gene_evidence(centroids, neighbors, cfg: Config):
    """Add matching-gene RNA stats to each centroid for the VLM prompt.

    For every channel with a panel gene, compute per neighbourhood:
      * ``gene``               — the matching RNA gene name
      * ``gene_count_medoid``  — transcripts in the medoid (representative) cell
      * ``gene_frac_pos``      — fraction of neighbourhood cells expressing it
      * ``gene_mean``          — mean transcripts/cell across the neighbourhood
    Channels without a panel gene get NaNs (the prompt falls back to image-only).
    """
    import numpy as np
    import pandas as pd
    from .data import load_gene_counts, PROTEIN_TO_GENE

    channels = list(centroids["channel"].unique())
    genes = [PROTEIN_TO_GENE[c] for c in channels if c in PROTEIN_TO_GENE]
    if not genes:
        return centroids
    barcodes, gdf = load_gene_counts(cfg, genes)

    centroids = centroids.copy()
    for col in ("gene", "gene_count_medoid", "gene_frac_pos", "gene_mean"):
        centroids[col] = np.nan
    centroids["gene"] = centroids["gene"].astype(object)

    # map of (channel, centroid_id) -> member cell_ids
    members = neighbors.groupby(["channel", "centroid_id"])["cell_id"].apply(list)

    for i, row in centroids.iterrows():
        gene = PROTEIN_TO_GENE.get(row["channel"])
        if gene is None or gene not in gdf.columns:
            continue
        mem = members.get((row["channel"], row["centroid_id"]), [])
        mem = [c for c in mem if c in gdf.index]
        col = gdf[gene]
        centroids.at[i, "gene"] = gene
        if row["centroid_cell"] in gdf.index:
            centroids.at[i, "gene_count_medoid"] = float(col.loc[row["centroid_cell"]])
        if mem:
            vals = col.loc[mem]
            centroids.at[i, "gene_frac_pos"] = float((vals > 0).mean())
            centroids.at[i, "gene_mean"] = float(vals.mean())
    return centroids


def run(cfg: Config, stage: str = "all", agent_gmm: bool = True,
        per_channel_umap: bool = False) -> None:
    import pandas as pd
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    def load(name):
        return pd.read_parquet(cfg.out(name))

    # ── Step 1–2: GMM background pre-filter ──
    if stage in ("all", "gmm"):
        bg = None
        if agent_gmm:
            from .gmm_agent import make_gemma_bg_decider
            bg = make_gemma_bg_decider(cfg)
        gmm_calls = run_gmm_prefilter(cfg, bg_decider=bg)
    else:
        from .gmm import CALLS_FILE as GMM_CALLS
        gmm_calls = load(GMM_CALLS)
    if stage == "gmm":
        return

    # ── Step 3: polygon crops ──
    if stage in ("all", "segment"):
        crop_index = make_crops(gmm_calls, cfg)
    else:
        from .segment import CROP_INDEX_FILE
        crop_index = load(CROP_INDEX_FILE)
    if stage == "segment":
        return

    # ── Step 4a: embed ──
    if stage in ("all", "embed"):
        emb_df = embed_crops(crop_index, cfg)
    else:
        from .embed import EMB_FILE
        emb_df = load(EMB_FILE)
    if stage == "embed":
        return

    # ── Step 4b: kNN neighbourhoods ──
    if stage in ("all", "knn"):
        neighbors, centroids = build_neighborhoods(emb_df, cfg)
    else:
        from .knn import NEIGHBORS_FILE, CENTROIDS_FILE
        neighbors, centroids = load(NEIGHBORS_FILE), load(CENTROIDS_FILE)
    if stage == "knn":
        return

    # ── Step 4c: VLM centroid classification ──
    if stage in ("all", "vlm"):
        if getattr(cfg, "probe_gate_enabled", False) and cfg.probe_path.exists():
            from .probe import load_probe, _xy
            print(f"[probe] gate active -> scoring centroids via {cfg.probe_path.name}")
            model = load_probe(cfg.probe_path, cfg)
            emb_df = load("embeddings.parquet")
            probe_df = centroids[["channel", "centroid_cell"]].merge(
                emb_df, left_on=["channel", "centroid_cell"], right_on=["channel", "cell_id"], how="inner"
            )
            if not probe_df.empty:
                X, _ = _xy(probe_df)
                # probe noise label is INDEX 1 (SIGNAL/NOISE -> 0/1)
                p_noise = model.predict_proba(X)[:, 1]
                probe_df["p_noise"] = p_noise
                centroids = centroids.merge(probe_df[["channel", "centroid_cell", "p_noise"]],
                                            on=["channel", "centroid_cell"], how="left")

        centroids = _attach_gene_evidence(centroids, neighbors, cfg)
        centroid_calls = classify_centroids(centroids, cfg)
    else:
        from .vlm import CALLS_FILE as VLM_CALLS
        centroid_calls = load(VLM_CALLS)
    if stage == "vlm":
        return

    # ── Step 5: propagate ──
    results = propagate_labels(gmm_calls, neighbors, centroid_calls, cfg)
    if stage == "propagate":
        return

    # ── Step 6: UMAP ──
    if stage in ("all", "viz"):
        make_umap(emb_df, results, cfg, per_channel=per_channel_umap)
    if stage == "viz":
        return

    # ── Step 7: protein-clustering UMAP comparison (baseline vs denoised) ──
    try:
        build_comparison(cfg)
    except Exception as exc:                           # noqa: BLE001
        print(f"[compare] skipped: {exc}")


def main() -> None:
    cfg, stage, no_agent_gmm, per_channel = _parse_args()
    run(cfg, stage=stage, agent_gmm=not no_agent_gmm, per_channel_umap=per_channel)


if __name__ == "__main__":
    main()
