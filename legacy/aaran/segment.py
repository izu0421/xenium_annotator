"""Step 3 — polygon-masked cell crops (protein stain + DAPI, 20% pad).

For each (cell, channel) flagged POTENTIAL_SIGNAL by the GMM pre-filter, extract
the segmented cell from the full-slide morphology image:
  * crop the polygon bounding box plus ``pad_pct`` padding on each side,
  * zero everything outside the cell polygon (NOT a square box),
  * stack [DAPI, protein] -> 2-channel crop saved as a TIF.

Crops are written to ``<crop_dir>/<channel>/<cell_id>.tif`` (2-page TIF:
page 0 = DAPI, page 1 = protein) and reused on subsequent runs.

Reading full-slide OME-TIFs is expensive, so crops are produced per channel:
the channel image (and DAPI) is opened once and all that channel's cells are
cropped from it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr
from PIL import Image, ImageDraw
from tqdm import tqdm

from .config import Config
from .data import dapi_image_path, load_polygons, protein_image_path

CROP_INDEX_FILE = "crop_index.parquet"


def _polygon_mask(poly_local: np.ndarray, h: int, w: int) -> np.ndarray:
    """Rasterise a polygon (local pixel coords) to a {0,1} uint8 mask via PIL."""
    mask = Image.new("L", (w, h), 0)
    pts = [(float(x), float(y)) for x, y in poly_local]
    if len(pts) >= 3:
        ImageDraw.Draw(mask).polygon(pts, outline=1, fill=1)
    return np.asarray(mask, dtype=np.uint8)


def _square_box(poly_px: np.ndarray, pad_pct: float) -> tuple[float, float, float, float]:
    """Square crop box (float coords) centred on the polygon bounding-box centre,
    sized to ``max(bbox_w, bbox_h) * (1 + 2*pad_pct)``.

    Centring on the bbox centre (not the polygon centroid) and using one square
    box for BOTH the SubCell embed and the VLM guarantees the displayed image and
    the drawn outline share the same frame — no centre mismatch.
    """
    min_x, min_y = poly_px.min(axis=0)
    max_x, max_y = poly_px.max(axis=0)
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    # side = max_dim * (1 + 2*pad_pct)  ->  pad_pct margin on EVERY side.
    half = max(max_x - min_x, max_y - min_y) / 2.0 * (1.0 + 2.0 * pad_pct)
    return cx - half, cy - half, cx + half, cy + half


def _crop_box(
    img: zarr.Array,
    box: tuple[float, float, float, float],
    img_h: int,
    img_w: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop ``img`` to integer pixel ``box`` (x0,y0,x1,y1), zero-padding out of
    bounds.  Returns ``(crop, (x0,y0,x1,y1))`` — UNMASKED (raw image pixels)."""
    x0 = int(np.floor(box[0])); y0 = int(np.floor(box[1]))
    x1 = int(np.ceil(box[2])); y1 = int(np.ceil(box[3]))
    dst_w, dst_h = x1 - x0, y1 - y0
    crop = np.zeros((dst_h, dst_w), dtype=img.dtype)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(img_w, x1), min(img_h, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch = img[sy0:sy1, sx0:sx1]
        crop[sy0 - y0: sy0 - y0 + patch.shape[0],
             sx0 - x0: sx0 - x0 + patch.shape[1]] = patch
    return crop, (x0, y0, x1, y1)


def _open_zarr(path: Path) -> tuple[zarr.Array, tifffile.TiffFile]:
    tif = tifffile.TiffFile(str(path))
    arr = zarr.open(tif.pages[0].aszarr(), mode="r")
    return arr, tif


def make_crops(gmm_calls: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Build polygon-masked 2-channel crops for all POTENTIAL_SIGNAL cell-channels.

    Returns an index DataFrame: cell_id | channel | crop_path.
    """
    out_path = config.out(CROP_INDEX_FILE)
    if out_path.exists():
        print(f"[segment] {out_path} exists — loading crop index.")
        return pd.read_parquet(out_path)

    crop_root = Path(config.crop_dir)
    crop_root.mkdir(parents=True, exist_ok=True)

    pot = gmm_calls[gmm_calls["first_call"] == "POTENTIAL_SIGNAL"]
    print(f"[segment] {len(pot)} potential-signal cell-channels to crop")

    poly, (img_h, img_w) = load_polygons(config)
    dapi_arr, dapi_tif = _open_zarr(dapi_image_path(config))

    records: list[dict] = []
    try:
        for channel, grp in pot.groupby("channel", sort=False):
            prot_path = protein_image_path(channel, config)
            if prot_path is None:
                print(f"  [segment] no image for channel {channel}; skipping")
                continue
            ch_dir = crop_root / channel
            ch_dir.mkdir(parents=True, exist_ok=True)
            prot_arr, prot_tif = _open_zarr(prot_path)
            try:
                for cid in tqdm(grp["cell_id"], desc=f"[segment] {channel}", leave=False):
                    if cid not in poly:
                        continue
                    crop_path = ch_dir / f"{cid}.tif"
                    if not crop_path.exists():
                        ppx = poly[cid]
                        # ONE square box in image coords, used for both DAPI and
                        # protein; UNMASKED so membrane signal outside the polygon
                        # is kept.  Same frame -> outline aligns with the image.
                        box = _square_box(ppx, config.crop_pad_pct)
                        prot_crop, (x0, y0, x1, y1) = _crop_box(prot_arr, box, img_h, img_w)
                        dapi_crop, _ = _crop_box(dapi_arr, box, img_h, img_w)
                        dh, dw = y1 - y0, x1 - x0
                        boundary = _polygon_mask(ppx - np.array([x0, y0]), dh, dw)
                        # page0 = DAPI, page1 = protein, page2 = polygon outline mask
                        tifffile.imwrite(str(crop_path),
                                         np.stack([dapi_crop, prot_crop,
                                                   boundary.astype(prot_crop.dtype)], axis=0))
                    records.append({"cell_id": cid, "channel": channel,
                                    "crop_path": str(crop_path)})
            finally:
                prot_tif.close()
    finally:
        dapi_tif.close()

    idx = pd.DataFrame(records)
    idx.to_parquet(out_path, index=False)
    print(f"[segment] wrote {len(idx)} crops -> {out_path}")
    return idx
