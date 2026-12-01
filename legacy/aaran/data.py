"""Data access for aaran.

Reads the Xenium output in ``config.dt_dir``:
  * ``cell_feature_matrix.h5``  — protein counts (feature_type "Protein Expression")
  * ``cells.parquet``           — cell centroids (for coordinate scaling)
  * ``cell_boundaries.parquet`` — per-cell polygon vertices (micron coords)
  * ``morphology_focus/chXXXX_<name>.ome.tif`` — full-slide channel images

Channel naming: protein marker names in the h5 (e.g. ``CD8A``) map to the
morphology file stem after ``chXXXX_`` (e.g. ``cd8a``) by lower-casing.  A few
markers come from composite stains; the mapping table below resolves those.
"""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import Config

PROTEIN_FEATURE_TYPE = "Protein Expression"
GENE_FEATURE_TYPE = "Gene Expression"

# Markers whose morphology file stem differs from ``marker.lower()``.
# Keys are upper-cased h5 marker names; values are morphology file stems.
_CHANNEL_STEM_OVERRIDES = {
    "CD45": "atp1a1_cd45_e-cadherin",       # CD45 lives in the boundary composite
    "E-CADHERIN": "atp1a1_cd45_e-cadherin",
    "VIMENTIN": "alphasma_vimentin",
    "ALPHASMA": "alphasma_vimentin",
}

# Protein marker -> matching RNA gene in the Xenium 405-gene panel.  The per-cell
# count of this gene is corroborating evidence for the antibody stain (e.g. a
# CD8A+ stain is more credible if the cell also transcribes CD8A).  Only markers
# with a panel gene are listed; HLA-DR (CD74) is absent from this panel.
PROTEIN_TO_GENE: dict[str, str] = {
    "PD-1": "PDCD1", "VISTA": "VSIR", "PD-L1": "CD274", "LAG-3": "LAG3",
    "CD16": "FCGR3A", "GranzymeB": "GZMB", "CD163": "CD163", "CD4": "CD4",
    "CD20": "MS4A1", "CD8A": "CD8A", "CD3E": "CD3E", "CD138": "SDC1",
    "CD11c": "ITGAX", "CD68": "CD68", "CD45RA": "PTPRC", "PCNA": "PCNA",
    "CD45RO": "PTPRC", "Ki-67": "MKI67", "Beta-catenin": "CTNNB1",
    "CD31": "PECAM1", "PTEN": "PTEN", "PanCK": "KRT8", "Vimentin": "VIM",
    "alphaSMA": "ACTA2", "CD45": "PTPRC", "E-Cadherin": "CDH1",
}


# ─── Protein counts ──────────────────────────────────────────────────────────

def load_protein_counts(config: Config) -> tuple[np.ndarray, list[str], sp.csr_matrix]:
    """Load the protein block of the h5 matrix.

    Returns ``(cell_ids, protein_names, counts)`` where ``counts`` is a
    ``[n_cells, n_proteins]`` CSR matrix.
    """
    h5_path = Path(config.dt_dir) / "cell_feature_matrix.h5"
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]], dtype=object)
        ftypes = np.array(
            [x.decode() for x in m["features"]["feature_type"][:]], dtype=object
        )
        data = m["data"][:]
        indices = m["indices"][:]      # feature (row) indices in CSC layout
        indptr = m["indptr"][:]        # per-cell column pointers
        shape = m["shape"][:]          # [n_features, n_cells]

    # 10x stores features × cells in CSC; build that then slice the protein rows.
    full = sp.csc_matrix((data, indices, indptr), shape=tuple(shape))
    prot_mask = ftypes.astype(str) == PROTEIN_FEATURE_TYPE
    prot_idx = np.where(prot_mask)[0]
    protein_names = [str(n) for n in names[prot_idx]]

    # [n_features, n_cells] -> [n_cells, n_proteins]
    counts = full[prot_idx, :].T.tocsr()
    return barcodes, protein_names, counts


def load_gene_counts(config: Config, genes: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Load per-cell RNA counts for the requested ``genes``.

    Returns ``(cell_ids, df)`` where ``df`` has one column per requested gene
    that exists in the panel (missing genes are silently skipped).  Used to give
    the VLM the matching-gene transcript count as corroborating evidence.
    """
    h5_path = Path(config.dt_dir) / "cell_feature_matrix.h5"
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]], dtype=object)
        ftypes = np.array(
            [x.decode() for x in m["features"]["feature_type"][:]], dtype=object)
        full = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                             shape=tuple(m["shape"][:]))

    gene_mask = ftypes.astype(str) == GENE_FEATURE_TYPE
    name_to_row = {str(n): i for i, n in zip(np.where(gene_mask)[0], names[gene_mask])}
    wanted = [g for g in dict.fromkeys(genes) if g in name_to_row]
    cols = {}
    for g in wanted:
        cols[g] = np.asarray(full[name_to_row[g], :].todense()).ravel()
    df = pd.DataFrame(cols, index=barcodes)
    return barcodes, df


# ─── Channel ↔ image-file mapping ────────────────────────────────────────────

def channel_to_stem(marker: str) -> str:
    """Map an h5 marker name to its morphology file stem."""
    up = marker.upper()
    if up in _CHANNEL_STEM_OVERRIDES:
        return _CHANNEL_STEM_OVERRIDES[up]
    return marker.lower()


def morphology_files(config: Config) -> dict[str, Path]:
    """Return ``{stem: path}`` for every ``chXXXX_<stem>.ome.tif`` file."""
    mdir = Path(config.dt_dir) / "morphology_focus"
    out: dict[str, Path] = {}
    for p in sorted(mdir.glob("ch*.ome.tif")):
        stem = re.sub(r"^ch\d+_", "", p.name).replace(".ome.tif", "")
        out[stem] = p
    return out


def protein_image_path(marker: str, config: Config) -> Path | None:
    """Resolve the full-slide morphology TIF for a protein marker."""
    files = morphology_files(config)
    stem = channel_to_stem(marker)
    return files.get(stem)


def dapi_image_path(config: Config) -> Path:
    files = morphology_files(config)
    if "dapi" not in files:
        raise FileNotFoundError("dapi channel not found in morphology_focus")
    return files["dapi"]


# ─── Cell polygons (in pixel coordinates) ────────────────────────────────────

def load_polygons(config: Config) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """Return ``({cell_id: [N,2] pixel polygon}, (img_h, img_w))``.

    Vertex coordinates in ``cell_boundaries.parquet`` are in microns.  They are
    scaled to morphology-image pixels using the exact ``pixel_size`` (µm/px) from
    ``experiment.xenium`` — the morphology image origin is micron (0, 0), so the
    map is simply ``pixel = micron / pixel_size`` (isotropic).

    A previous version approximated the scale as ``(img_dim - 1) / centroid.max()``,
    which is systematically too large (a centroid sits at a cell *centre*, ~half a
    cell + margin inside the image edge) and anisotropic (x, y solved separately).
    The resulting sub-cell drift grew with distance from the origin, so crops
    missed part of the cell and the drawn outline was offset from the stain.
    """
    import tifffile

    dt = Path(config.dt_dir)

    dapi_path = dapi_image_path(config)
    with tifffile.TiffFile(str(dapi_path)) as tif:
        img_h, img_w = tif.pages[0].shape[:2]

    pixel_size = _pixel_size_um(config)          # µm per pixel (e.g. 0.2125)
    scale = 1.0 / pixel_size                     # px per µm, isotropic

    bdf = pd.read_parquet(
        dt / "cell_boundaries.parquet", columns=["cell_id", "vertex_x", "vertex_y"]
    )
    bdf["px"] = bdf["vertex_x"] * scale
    bdf["py"] = bdf["vertex_y"] * scale

    poly = {
        cid: g[["px", "py"]].to_numpy()
        for cid, g in bdf.groupby("cell_id", sort=False)
    }
    return poly, (img_h, img_w)


def _pixel_size_um(config: Config) -> float:
    """Morphology-image pixel size in microns, read from ``experiment.xenium``."""
    import json

    meta_path = Path(config.dt_dir) / "experiment.xenium"
    with open(meta_path) as fh:
        meta = json.load(fh)
    px = meta.get("pixel_size")
    if not px or px <= 0:
        raise ValueError(f"invalid pixel_size in {meta_path}: {px!r}")
    return float(px)
