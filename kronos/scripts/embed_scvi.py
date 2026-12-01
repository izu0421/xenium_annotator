"""Embed per-cell gene expression with scVI.

Trains an scVI VAE on the raw Xenium ``Gene Expression`` counts (405-gene
panel) and exports the latent posterior mean per cell:

    out/scvi_embeddings.parquet
        cell_id, scvi_0 ... scvi_<n_latent-1>

scVI wants raw counts (it models them with a NB/ZINB likelihood), so we read
counts straight from ``cell_feature_matrix.h5`` — NOT the log1p cache.

Usage:
    python embed_scvi.py                    # train + export (once)
    python embed_scvi.py --max-epochs 10    # quicker
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from config import Config

GENE_FEATURE_TYPE = "Gene Expression"


def load_counts(cfg: Config):
    """Raw gene counts [cells, genes] + cell ids + gene names from the h5."""
    h5_path = Path(cfg.dt_dir) / "cell_feature_matrix.h5"
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]], dtype=object)
        ftypes = np.array([x.decode() for x in m["features"]["feature_type"][:]], dtype=object)
        full = sp.csc_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:]),
        )
    gene_rows = np.where(ftypes.astype(str) == GENE_FEATURE_TYPE)[0]
    gene_names = [str(n) for n in names[gene_rows]]
    counts = full[gene_rows, :].T.tocsr()                    # [cells, genes]
    return barcodes, counts, gene_names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    cfg = Config()
    out_path = cfg.out(cfg.scvi_embeddings_file)
    model_dir = cfg.out(cfg.scvi_model_dir)

    import anndata as ad
    import scvi

    barcodes, counts, gene_names = load_counts(cfg)
    print(f"[scvi] counts {counts.shape} ({len(gene_names)} genes)")

    adata = ad.AnnData(X=counts)
    adata.obs_names = barcodes
    adata.var_names = gene_names

    scvi.settings.seed = cfg.seed
    scvi.model.SCVI.setup_anndata(adata)

    if (model_dir / "model.pt").exists():
        print(f"[scvi] loading existing model from {model_dir}")
        model = scvi.model.SCVI.load(str(model_dir), adata=adata)
    else:
        model = scvi.model.SCVI(
            adata,
            n_latent=cfg.scvi_latent_dim,
            n_layers=2,
            gene_likelihood="nb",
        )
        model.train(
            max_epochs=args.max_epochs or cfg.scvi_max_epochs,
            batch_size=cfg.scvi_batch_size,
            accelerator="gpu",
            devices=[args.gpu],
            early_stopping=True,
        )
        model.save(str(model_dir), overwrite=True)
        print(f"[scvi] model saved -> {model_dir}")

    latent = model.get_latent_representation(adata)          # [cells, n_latent]
    df = pd.DataFrame({"cell_id": barcodes})
    for i in range(latent.shape[1]):
        df[f"scvi_{i}"] = latent[:, i].astype(np.float32)
    df.to_parquet(out_path, index=False)
    print(f"[scvi] wrote {len(df)} rows x {latent.shape[1]} dims -> {out_path}")


if __name__ == "__main__":
    main()
