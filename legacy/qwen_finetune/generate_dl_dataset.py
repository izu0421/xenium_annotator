from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import tifffile
import zarr

'''
python generate_dl_dataset.py --dt-dir dt --out-dir dt_out/dl_dataset 

'''
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Xenium DL dataset with per-cell crops and top genes.")
    parser.add_argument("--dt-dir", type=Path, default=Path("dt"), help="Input Xenium dt directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dt_out/dl_dataset"),
        help="Output dataset directory",
    )
    parser.add_argument("--pad-pct", type=float, default=0.1, help="Padding percentage around the cell bounding box. E.g. 0.1 means 10% padding.")
    parser.add_argument("--max-cells", type=int, default=None, help="Optional cap on number of cells to export")
    return parser.parse_args()


def channel_name_from_file(path: Path) -> str:
    stem = path.name.replace(".ome.tif", "")
    if "_" in stem:
        return stem.split("_", 1)[1]
    return stem


def is_protein_channel(name: str) -> bool:
    lower = name.lower()
    if lower == "dapi":
        return False
    if "background" in lower:
        return False
    if lower == "18s":
        return False
    return True


def get_top_genes_for_cell(
    cell_idx: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    gene_mask: np.ndarray,
    feature_names: np.ndarray,
    top_k: int = 20,
) -> str:
    start = int(indptr[cell_idx])
    end = int(indptr[cell_idx + 1])
    rows = indices[start:end]
    vals = data[start:end]
    keep = gene_mask[rows]
    if not np.any(keep):
        return ""

    gene_rows = rows[keep]
    gene_vals = vals[keep]
    order = np.argsort(-gene_vals)[:top_k]
    top_gene_names = [feature_names[gene_rows[i]] for i in order]
    return ";".join(top_gene_names)


def crop_and_mask_channel(
    image: np.ndarray,
    poly_dst: np.ndarray,
    dst_w: int,
    dst_h: int,
    src_x0: int,
    src_y0: int,
    src_x1: int,
    src_y1: int,
) -> np.ndarray:
    img_h = int(image.shape[0])
    img_w = int(image.shape[1])

    actual_src_x0 = max(0, src_x0)
    actual_src_y0 = max(0, src_y0)
    actual_src_x1 = min(img_w, src_x1)
    actual_src_y1 = min(img_h, src_y1)

    crop = np.zeros((dst_h, dst_w), dtype=image.dtype)
    if actual_src_y1 <= actual_src_y0 or actual_src_x1 <= actual_src_x0:
        return crop

    patch = image[actual_src_y0:actual_src_y1, actual_src_x0:actual_src_x1]

    dst_y0 = actual_src_y0 - src_y0
    dst_x0 = actual_src_x0 - src_x0
    dst_y1 = dst_y0 + patch.shape[0]
    dst_x1 = dst_x0 + patch.shape[1]

    crop[dst_y0:dst_y1, dst_x0:dst_x1] = patch

    # Create mask using the cell polygon
    mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
    # the drawing function expects coordinates as integers
    cv2.fillPoly(mask, [poly_dst.astype(np.int32)], 1)

    # Apply the mask (background -> 0)
    crop = crop * mask
    return crop


def load_existing_master_cell_ids(master_path: Path, expected_fieldnames: list[str]) -> set[str]:
    if not master_path.exists():
        return set()

    with master_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected_fieldnames:
            raise ValueError(
                f"Existing master sheet header does not match expected fields: {master_path}"
            )
        return {str(row["cell_id"]) for row in reader if row.get("cell_id")}


def main() -> None:
    args = parse_args()

    dt_dir = args.dt_dir
    out_dir = args.out_dir
    pad_pct = float(args.pad_pct)

    channel_files = sorted((dt_dir / "morphology_focus").glob("ch*.ome.tif"))
    if not channel_files:
        raise FileNotFoundError(f"No channel files found in {dt_dir / 'morphology_focus'}")

    channel_names = [channel_name_from_file(path) for path in channel_files]
    channel_path_map = {name: path for name, path in zip(channel_names, channel_files)}
    if "dapi" not in channel_path_map:
        raise ValueError("Could not locate DAPI channel in morphology_focus files")

    protein_channels = [name for name in channel_names if is_protein_channel(name)]

    cells = pd.read_parquet(dt_dir / "cells.parquet")[["cell_id", "x_centroid", "y_centroid"]]

    with h5py.File(dt_dir / "cell_feature_matrix.h5", "r") as h5f:
        barcodes = np.array([x.decode() for x in h5f["matrix"]["barcodes"][:]])
        feature_names = np.array([x.decode() for x in h5f["matrix"]["features"]["name"][:]], dtype=object)
        feature_types = np.array([x.decode() for x in h5f["matrix"]["features"]["feature_type"][:]], dtype=object)
        gene_mask = np.char.find(np.char.lower(feature_types.astype(str)), "gene expression") >= 0

        indptr = h5f["matrix"]["indptr"][:]
        indices = h5f["matrix"]["indices"][:]
        data = h5f["matrix"]["data"][:]

    order_df = pd.DataFrame({"cell_idx": np.arange(barcodes.shape[0], dtype=np.int64), "cell_id": barcodes})
    merged = order_df.merge(cells, on="cell_id", how="inner")
    merged = merged.sort_values("cell_idx").reset_index(drop=True)

    if args.max_cells is not None:
        merged = merged.iloc[: args.max_cells].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    dapi_dir = out_dir / "dapi"
    dapi_dir.mkdir(parents=True, exist_ok=True)

    protein_dirs: dict[str, Path] = {}
    for protein in protein_channels:
        protein_dir = out_dir / "proteins" / protein
        protein_dir.mkdir(parents=True, exist_ok=True)
        protein_dirs[protein] = protein_dir

    tiff_handles: dict[str, tifffile.TiffFile] = {}
    channel_stores = {}
    channel_images = {}
    for name, path in channel_path_map.items():
        tif_handle = tifffile.TiffFile(str(path))
        if len(tif_handle.pages) == 0:
            tif_handle.close()
            raise ValueError(f"No TIFF pages found in {path}")
        store = tif_handle.pages[0].aszarr()
        channel_images[name] = zarr.open(store, mode="r")
        tiff_handles[name] = tif_handle
        channel_stores[name] = store

    dapi_image = channel_images["dapi"]

    img_h = int(dapi_image.shape[0])
    img_w = int(dapi_image.shape[1])
    scale_x = (img_w - 1) / float(merged["x_centroid"].max())
    scale_y = (img_h - 1) / float(merged["y_centroid"].max())

    print("Loading and scaling cell boundaries...")
    boundaries_df = pd.read_parquet(dt_dir / "cell_boundaries.parquet")[["cell_id", "vertex_x", "vertex_y"]]
    boundaries_df["vertex_x_px"] = boundaries_df["vertex_x"] * scale_x
    boundaries_df["vertex_y_px"] = boundaries_df["vertex_y"] * scale_y
    poly_dict = boundaries_df.groupby("cell_id").apply(lambda df: df[["vertex_x_px", "vertex_y_px"]].values).to_dict()
    print(f"Loaded boundaries for {len(poly_dict)} cells.")

    master_path = out_dir / "master_sheet.csv"
    fieldnames = ["cell_id", "genes", "dapi_image"] + [f"protein_{p}_image" for p in protein_channels]
    existing_master_cell_ids = load_existing_master_cell_ids(master_path, fieldnames)

    try:
        write_header = not master_path.exists()
        open_mode = "a" if master_path.exists() else "w"

        with master_path.open(open_mode, newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            total = len(merged)
            skipped_cells = 0
            new_rows_written = 0
            image_crops_written = 0
            for i, row in merged.iterrows():
                cell_id = str(row["cell_id"])
                dapi_path = dapi_dir / f"{cell_id}.tif"
                protein_paths = {
                    protein: protein_dirs[protein] / f"{cell_id}.tif" for protein in protein_channels
                }

                dapi_exists = dapi_path.exists()
                protein_exists = {protein: path.exists() for protein, path in protein_paths.items()}
                all_outputs_exist = dapi_exists and all(protein_exists.values())
                has_master_row = cell_id in existing_master_cell_ids

                if has_master_row and all_outputs_exist:
                    skipped_cells += 1
                    if (i + 1) % 100 == 0 or i + 1 == total:
                        print(
                            f"Processed {i + 1}/{total} cells "
                            f"(skipped={skipped_cells}, rows_added={new_rows_written}, images_written={image_crops_written})"
                        )
                    continue

                cell_idx = int(row["cell_idx"])
                
                poly = poly_dict.get(cell_id)
                if poly is None:
                    continue

                min_x, min_y = poly.min(axis=0)
                max_x, max_y = poly.max(axis=0)

                w = max_x - min_x
                h = max_y - min_y

                pad_x = w * pad_pct
                pad_y = h * pad_pct

                src_x0 = int(np.floor(min_x - pad_x))
                src_y0 = int(np.floor(min_y - pad_y))
                src_x1 = int(np.ceil(max_x + pad_x))
                src_y1 = int(np.ceil(max_y + pad_y))

                dst_w = src_x1 - src_x0
                dst_h = src_y1 - src_y0

                if dst_w <= 0 or dst_h <= 0:
                    continue

                poly_dst = poly - np.array([src_x0, src_y0])

                if not dapi_exists:
                    dapi_crop = crop_and_mask_channel(
                        dapi_image, poly_dst, dst_w, dst_h, src_x0, src_y0, src_x1, src_y1
                    )
                    tifffile.imwrite(dapi_path, dapi_crop)
                    image_crops_written += 1

                for protein in protein_channels:
                    if protein_exists[protein]:
                        continue

                    protein_image = channel_images[protein]
                    protein_crop = crop_and_mask_channel(
                        protein_image, poly_dst, dst_w, dst_h, src_x0, src_y0, src_x1, src_y1
                    )
                    protein_path = protein_paths[protein]
                    tifffile.imwrite(protein_path, protein_crop)
                    image_crops_written += 1

                if not has_master_row:
                    genes = get_top_genes_for_cell(
                        cell_idx=cell_idx,
                        indptr=indptr,
                        indices=indices,
                        data=data,
                        gene_mask=gene_mask,
                        feature_names=feature_names,
                        top_k=20,
                    )

                    out_row = {
                        "cell_id": cell_id,
                        "genes": genes,
                        "dapi_image": str(dapi_path.relative_to(out_dir)),
                    }

                    for protein in protein_channels:
                        out_row[f"protein_{protein}_image"] = str(
                            protein_paths[protein].relative_to(out_dir)
                        )

                    writer.writerow(out_row)
                    existing_master_cell_ids.add(cell_id)
                    new_rows_written += 1

                if (i + 1) % 100 == 0 or i + 1 == total:
                    print(
                        f"Processed {i + 1}/{total} cells "
                        f"(skipped={skipped_cells}, rows_added={new_rows_written}, images_written={image_crops_written})"
                    )
    finally:
        for store in channel_stores.values():
            store.close()
        for tif_handle in tiff_handles.values():
            tif_handle.close()

    print(f"Done. Output written to: {out_dir}")
    print(f"Master sheet: {master_path}")


if __name__ == "__main__":
    main()
