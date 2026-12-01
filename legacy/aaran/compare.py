"""Step 7 — protein-clustering UMAP comparison (port of spacetypist's
``0_0_compare_clustering.ipynb``).

Compares clustering of the per-cell protein matrix **before** and **after**
aaran denoising, to show that removing background sharpens cell-type structure:

  * **baseline**  — raw protein counts, ``normalize_total`` + ``log1p``, then
    PCA → kNN → UMAP → Leiden.
  * **denoised**  — the *corrected* intensity: the GMM background threshold is
    subtracted from every count (``max(count - threshold, 0)``) and any
    cell-channel called NOISE in ``signal_noise_matrix.csv`` is zeroed, then the
    same ``normalize_total`` + ``log1p`` + PCA → kNN → UMAP → Leiden.

Both are clustered on the **same set of cells** (those present in the signal/
noise matrix) for a fair side-by-side comparison.

Outputs (in ``out_dir``):
  * ``compare_umap.png``          — baseline vs denoised UMAP, coloured by Leiden
  * ``compare_signal_markers.png``— same UMAPs coloured by #SIGNAL markers/cell
  * ``compare_signal_rate.png``   — per-cluster × channel SIGNAL-rate heatmap
  * ``compare_clustering.parquet``— per-cell umap coords + leiden for both views

Usage:
    cd /home/yzy21/yy
    micromamba run -n gemma python -m aaran.compare --out-dir aaran/out
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import Config
from .data import load_protein_counts
from .gmm import THRESH_FILE
from .propagate import MATRIX_CSV

COMPARE_UMAP = "compare_umap.png"
COMPARE_MARKERS = "compare_signal_markers.png"
COMPARE_RATE = "compare_signal_rate.png"
COMPARE_PARQUET = "compare_clustering.parquet"


def _cluster(adata, n_pcs: int, resolution: float = 0.5, seed: int = 0) -> None:
    """normalize_total + log1p already applied; PCA -> kNN -> UMAP -> Leiden."""
    import scanpy as sc
    sc.pp.pca(adata, n_comps=n_pcs, use_highly_variable=False, random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs, random_state=seed)
    sc.tl.umap(adata, random_state=seed)
    sc.tl.leiden(adata, resolution=resolution, key_added="leiden",
                 n_iterations=2, random_state=seed)


def _norm_log(adata) -> None:
    import scanpy as sc
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)


def _match_snm_columns(var_names, snm_cols: set[str]) -> dict[str, str]:
    """Map h5 protein names (possibly ``-N`` deduped) to SNM column names."""
    def find(pname: str):
        up = pname.upper()
        if up in snm_cols:
            return up
        stripped = re.sub(r"-\d+$", "", up)
        return stripped if stripped in snm_cols else None

    return {p: c for p in var_names if (c := find(p)) is not None}


def build_comparison(config: Config, resolution: float = 0.5) -> Path:
    import anndata as ad
    import scanpy as sc

    out = config.out_dir
    snm_path = config.out(MATRIX_CSV)
    if not snm_path.exists():
        raise FileNotFoundError(f"{snm_path} not found — run the pipeline first.")

    # ── load protein counts as AnnData ──
    cell_ids, protein_names, counts = load_protein_counts(config)
    if config.max_cells > 0 and config.max_cells < len(cell_ids):
        # match the pipeline's random subset so cell_ids line up with the SNM
        rng = np.random.default_rng(config.subset_seed)
        sel = np.sort(rng.choice(len(cell_ids), size=config.max_cells, replace=False))
        cell_ids, counts = cell_ids[sel], counts[sel]
    counts = counts.tocsr()
    adata = ad.AnnData(X=counts.astype(np.float32),
                       obs=pd.DataFrame(index=[str(c) for c in cell_ids]),
                       var=pd.DataFrame(index=[str(p) for p in protein_names]))

    snm = pd.read_csv(snm_path, index_col=0)
    snm.index = snm.index.astype(str)
    name_map = _match_snm_columns(adata.var_names, set(snm.columns))
    print(f"[compare] matched {len(name_map)}/{adata.n_vars} markers to SNM columns")

    common = adata.obs_names.intersection(snm.index)
    print(f"[compare] {len(common):,} cells common to counts and SNM")
    adata = adata[common].copy()
    snm = snm.loc[common]

    n_pcs = min(20, adata.n_vars - 1)

    # ── thresholds for background subtraction ──
    thr = pd.read_csv(config.out(THRESH_FILE)).set_index("channel")["threshold"].to_dict()

    # ── baseline: raw counts, normalize+log1p ──
    base = adata.copy()
    _norm_log(base)
    _cluster(base, n_pcs, resolution)

    # ── denoised: background-subtracted intensity + NOISE zeroed ──
    den = adata.copy()
    X = den.X.toarray() if sp.issparse(den.X) else den.X.copy()
    n_zeroed = total = 0
    for h5_name, snm_col in name_map.items():
        pidx = den.var_names.get_loc(h5_name)
        # subtract the GMM background threshold (corrected intensity, clipped at 0)
        t = float(thr.get(snm_col, 0.0))
        X[:, pidx] = np.clip(X[:, pidx] - t, 0.0, None)
        # zero NOISE cell-channels
        noise = (snm[snm_col] == "NOISE").to_numpy()
        X[noise, pidx] = 0.0
        n_zeroed += int(noise.sum())
        total += len(common)
    den.X = sp.csr_matrix(X)
    print(f"[compare] zeroed {n_zeroed:,}/{total:,} entries "
          f"({n_zeroed / total:.1%} NOISE) and subtracted GMM background")
    _norm_log(den)
    _cluster(den, n_pcs, resolution)

    print(f"[compare] baseline clusters: {base.obs['leiden'].nunique()}  "
          f"denoised clusters: {den.obs['leiden'].nunique()}")

    # ── save coords ──
    coord = pd.DataFrame(index=common)
    coord["base_umap_x"] = base.obsm["X_umap"][:, 0]
    coord["base_umap_y"] = base.obsm["X_umap"][:, 1]
    coord["base_leiden"] = base.obs["leiden"].to_numpy()
    coord["den_umap_x"] = den.obsm["X_umap"][:, 0]
    coord["den_umap_y"] = den.obsm["X_umap"][:, 1]
    coord["den_leiden"] = den.obs["leiden"].to_numpy()
    coord.to_parquet(config.out(COMPARE_PARQUET))

    _render(base, den, snm, name_map, common, config)
    print(f"[compare] wrote {config.out(COMPARE_UMAP)}")
    return config.out(COMPARE_UMAP)


def _render(base, den, snm, name_map, common, config: Config) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def scatter(ax, adata, color, title, **kw):
        obj = ax.scatter(adata.obsm["X_umap"][:, 0], adata.obsm["X_umap"][:, 1],
                         c=color, s=2, alpha=0.5, linewidths=0, **kw)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        return obj

    # 1) UMAP coloured by Leiden
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, adata, title in [
        (axes[0], base, f"Baseline ({base.n_obs:,} cells)"),
        (axes[1], den, f"Denoised — bg-subtracted + NOISE removed ({den.n_obs:,} cells)"),
    ]:
        lab = adata.obs["leiden"].astype(int).to_numpy()
        ncl = lab.max() + 1
        obj = scatter(ax, adata, lab, title,
                      cmap=plt.colormaps["tab20"].resampled(ncl),
                      vmin=0, vmax=ncl - 1)
        fig.colorbar(obj, ax=ax, label="Leiden cluster", fraction=0.04, pad=0.02)
    fig.suptitle("Protein clustering: before vs after aaran denoising", fontsize=13, y=1.0)
    plt.tight_layout()
    fig.savefig(config.out(COMPARE_UMAP), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 2) UMAP coloured by #SIGNAL markers per cell
    n_signal = (snm == "SIGNAL").sum(axis=1).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, adata, title in [
        (axes[0], base, "Baseline — #SIGNAL markers/cell"),
        (axes[1], den, "Denoised — #SIGNAL markers/cell"),
    ]:
        obj = scatter(ax, adata, n_signal, title, cmap="viridis")
        fig.colorbar(obj, ax=ax, label="# SIGNAL markers", fraction=0.04, pad=0.02)
    plt.tight_layout()
    fig.savefig(config.out(COMPARE_MARKERS), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 3) per-cluster × channel SIGNAL-rate heatmap (denoised clustering)
    cols = list(name_map.values())
    binm = (snm[cols] == "SIGNAL").astype(int)
    binm["leiden"] = den.obs["leiden"].to_numpy()
    rate = (binm.groupby("leiden")[cols].mean()
            .sort_index(key=lambda x: x.astype(int)))
    fig, ax = plt.subplots(figsize=(len(cols) * 0.6 + 2, rate.shape[0] * 0.45 + 1.5))
    im = ax.imshow(rate.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(rate.shape[0]))
    ax.set_yticklabels(rate.index.tolist(), fontsize=8)
    ax.set_xlabel("Protein channel")
    ax.set_ylabel("Leiden cluster (denoised)")
    ax.set_title("SIGNAL rate per cluster × channel", fontsize=11)
    for i in range(rate.shape[0]):
        for j in range(len(cols)):
            ax.text(j, i, f"{rate.to_numpy()[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="#333")
    fig.colorbar(im, ax=ax, label="SIGNAL rate", fraction=0.04, pad=0.02)
    plt.tight_layout()
    fig.savefig(config.out(COMPARE_RATE), dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="aaran protein-clustering UMAP comparison")
    p.add_argument("--out-dir", default="aaran/out")
    p.add_argument("--dt-dir", default="aaran/dt")
    p.add_argument("--max-cells", type=int, default=0,
                   help="match the pipeline's --max-cells (for smoke subsets)")
    p.add_argument("--resolution", type=float, default=0.5)
    args = p.parse_args()
    cfg = Config(dt_dir=Path(args.dt_dir), out_dir=Path(args.out_dir),
                 max_cells=args.max_cells)
    build_comparison(cfg, resolution=args.resolution)


if __name__ == "__main__":
    main()
