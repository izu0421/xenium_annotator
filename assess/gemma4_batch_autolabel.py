#!/usr/bin/env python3
"""Batch auto-label sampled Xenium crops with Gemma4.

This script reads assess/annotations/sample_100_per_channel.csv, builds a
triptych image per sample (DAPI, protein scaled per-image, protein scaled
globally, with segmentation boundary), sends it to Gemma4, and writes
SIGNAL/NOISE calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from matplotlib import cm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch auto-label with Gemma4")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to jepa repo root",
    )
    parser.add_argument(
        "--space-agent-root",
        type=Path,
        default=Path("/home/yzy21/yy/space_agent"),
        help="Path to space_agent repo",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("/home/yzy21/yy/space_agent/gemma4_qlora_checkpoints/final"),
        help="Gemma4 finetuned checkpoint directory",
    )
    parser.add_argument(
        "--sample-csv",
        type=Path,
        default=None,
        help="Input sample csv (default: assess/annotations/sample_100_per_channel.csv)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output auto-label csv (default: assess/annotations/gemma4_autolabels.csv)",
    )
    parser.add_argument(
        "--triptych-dir",
        type=Path,
        default=None,
        help="Directory for cached triptych PNGs",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--merge-into-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def ensure_paths(args: argparse.Namespace) -> Dict[str, Path]:
    repo = args.repo.resolve()
    assess = repo / "assess"
    annot_dir = assess / "annotations"
    annot_dir.mkdir(parents=True, exist_ok=True)

    sample_csv = args.sample_csv.resolve() if args.sample_csv else annot_dir / "sample_100_per_channel.csv"
    output_csv = args.output_csv.resolve() if args.output_csv else annot_dir / "gemma4_autolabels.csv"
    triptych_dir = args.triptych_dir.resolve() if args.triptych_dir else annot_dir / "triptych_cache"
    triptych_dir.mkdir(parents=True, exist_ok=True)

    if not sample_csv.exists():
        raise FileNotFoundError(f"Sample CSV not found: {sample_csv}")
    if not args.checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {args.checkpoint_dir}")
    if not args.space_agent_root.exists():
        raise FileNotFoundError(f"space_agent root not found: {args.space_agent_root}")

    return {
        "repo": repo,
        "assess": assess,
        "annot_dir": annot_dir,
        "sample_csv": sample_csv,
        "output_csv": output_csv,
        "triptych_dir": triptych_dir,
        "global_scale_cache": annot_dir / "protein_global_scale.json",
    }


def load_top_genes_map(repo: Path, top_k: int = 5) -> Dict[str, str]:
    scripts_dir = repo / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from config import Config
    from data import load_rna

    cfg = Config()
    cell_ids, rna, gene_names = load_rna(cfg)

    top_idx = np.argpartition(rna, kth=max(0, rna.shape[1] - top_k), axis=1)[:, -top_k:]
    top_vals = np.take_along_axis(rna, top_idx, axis=1)
    sort_idx = np.argsort(-top_vals, axis=1)
    top_sorted = np.take_along_axis(top_idx, sort_idx, axis=1)

    out: Dict[str, str] = {}
    for i, cid in enumerate(cell_ids.tolist()):
        genes = [gene_names[j] for j in top_sorted[i] if float(rna[i, j]) > 0.0]
        out[cid] = ", ".join(genes[:top_k]) if genes else "(no RNA counts)"
    return out


def compute_global_protein_scale(paths: List[str], stride: int = 2) -> Tuple[float, float]:
    vals = []
    for p in paths:
        try:
            a = tifffile.imread(p)
            prot = np.asarray(a[1], dtype=np.float32)
            vals.append(prot[::stride, ::stride].reshape(-1))
        except Exception:
            continue

    if not vals:
        return 0.0, 1.0

    x = np.concatenate(vals)
    lo, hi = np.percentile(x, [1.0, 99.8])
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def get_global_scale(cache_path: Path, paths: List[str]) -> Tuple[float, float]:
    cache_key = f"n={len(paths)}"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("key") == cache_key:
                return float(cached["lo"]), float(cached["hi"])
        except Exception:
            pass

    lo, hi = compute_global_protein_scale(paths)
    try:
        cache_path.write_text(json.dumps({"key": cache_key, "lo": lo, "hi": hi}, indent=2))
    except Exception:
        pass
    return lo, hi


def mask_boundary(mask: np.ndarray) -> np.ndarray | None:
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    eroded = m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & (~eroded)


def build_triptych_png(
    crop_path: str,
    sample_id: int,
    triptych_dir: Path,
    global_lo: float,
    global_hi: float,
) -> Path:
    out_path = triptych_dir / f"{sample_id:06d}.png"
    if out_path.exists():
        return out_path

    a = tifffile.imread(crop_path)
    dapi = np.asarray(a[0], dtype=np.float32)
    prot = np.asarray(a[1], dtype=np.float32)

    boundary = None
    if np.asarray(a).ndim >= 3 and a.shape[0] > 2:
        boundary = mask_boundary(a[2])

    d1, d99 = np.percentile(dapi, [1, 99])
    if d99 <= d1:
        d99 = d1 + 1e-6
    dapi_n = np.clip((dapi - d1) / (d99 - d1), 0.0, 1.0)

    p1, p99 = np.percentile(prot, [1, 99])
    if p99 <= p1:
        p99 = p1 + 1e-6
    prot_local = np.clip((prot - p1) / (p99 - p1), 0.0, 1.0)
    prot_global = np.clip((prot - global_lo) / (global_hi - global_lo + 1e-6), 0.0, 1.0)

    magma = cm.get_cmap("magma")
    dapi_rgb = np.stack([dapi_n, dapi_n, dapi_n], axis=-1)
    local_rgb = magma(prot_local)[..., :3]
    global_rgb = magma(prot_global)[..., :3]

    if boundary is not None:
        cyan = np.array([0.0, 1.0, 1.0], dtype=np.float32)
        dapi_rgb[boundary] = cyan
        local_rgb[boundary] = cyan
        global_rgb[boundary] = cyan

    trip = np.concatenate([dapi_rgb, local_rgb, global_rgb], axis=1)
    trip_u8 = (np.clip(trip, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(trip_u8).save(out_path)
    return out_path


def main() -> None:
    args = parse_args()
    paths = ensure_paths(args)

    if str(args.space_agent_root) not in sys.path:
        sys.path.insert(0, str(args.space_agent_root))
    from inference_gemma4_qlora import Gemma4QLoRAInference

    ann = pd.read_csv(paths["sample_csv"])
    top_genes_map = load_top_genes_map(paths["repo"])

    all_paths = ann["crop_path"].dropna().astype(str).unique().tolist()
    global_lo, global_hi = get_global_scale(paths["global_scale_cache"], all_paths)
    print(f"Global protein display scale: lo={global_lo:.3f}, hi={global_hi:.3f}")

    done_ids = set()
    rows = []
    if paths["output_csv"].exists() and not args.overwrite_existing:
        prev = pd.read_csv(paths["output_csv"])
        if "sample_id" in prev.columns:
            done_ids = set(prev["sample_id"].tolist())
        rows = prev.to_dict("records")
        print(f"Loaded existing output with {len(prev)} rows")

    infer = Gemma4QLoRAInference(
        checkpoint_dir=str(args.checkpoint_dir),
        device="cuda",
        enable_thinking=False,
    )

    run_df = ann.iloc[int(args.start_idx):].copy()
    if args.max_samples is not None:
        run_df = run_df.head(int(args.max_samples))

    total = len(run_df)
    print(f"Auto-label rows this run: {total}")

    processed = 0
    for _, r in run_df.iterrows():
        sid = int(r["sample_id"])
        if sid in done_ids and not args.overwrite_existing:
            continue

        crop_path = Path(str(r["crop_path"]))
        if not crop_path.exists():
            rows.append(
                {
                    "sample_id": sid,
                    "cell_id": r["cell_id"],
                    "channel": r["channel"],
                    "call": "UNKNOWN",
                    "confidence": 0.0,
                    "reasoning": f"missing crop: {crop_path}",
                }
            )
            continue

        trip_path = build_triptych_png(
            str(crop_path), sid, paths["triptych_dir"], global_lo, global_hi
        )
        genes = top_genes_map.get(r["cell_id"], "")
        genes_str = f"Top expressed genes: {genes}" if genes else ""

        marker = str(r["channel"])
        marker_desc = (
            f"{marker} (triptych: DAPI | protein local scale | protein global scale; "
            "cyan=cell boundary)"
        )

        try:
            out = infer.infer_signal_noise(
                image_path=str(trip_path),
                marker_name=marker_desc,
                genes=genes_str,
                include_image=True,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            call = str(out.get("call", "NOISE")).upper()
            call = "SIGNAL" if call == "SIGNAL" else "NOISE"
            conf = float(out.get("confidence", 0.5))
            reason = str(out.get("reasoning", ""))
        except Exception as e:
            call, conf, reason = "UNKNOWN", 0.0, f"error: {e}"

        rows.append(
            {
                "sample_id": sid,
                "cell_id": r["cell_id"],
                "channel": r["channel"],
                "call": call,
                "confidence": conf,
                "reasoning": reason,
                "triptych_path": str(trip_path),
                "genes": genes_str,
            }
        )

        processed += 1
        if processed % int(args.save_every) == 0:
            pd.DataFrame(rows).drop_duplicates(subset=["sample_id"], keep="last").to_csv(
                paths["output_csv"], index=False
            )
            print(f"[{processed}] checkpoint saved -> {paths['output_csv']}")

    auto_df = pd.DataFrame(rows).drop_duplicates(subset=["sample_id"], keep="last").sort_values("sample_id")
    auto_df.to_csv(paths["output_csv"], index=False)
    print(f"Finished. Saved {len(auto_df)} rows to {paths['output_csv']}")

    if args.merge_into_sample:
        merged = ann.merge(auto_df[["sample_id", "call", "confidence", "reasoning"]], on="sample_id", how="left")
        mask = merged["call"].isin(["SIGNAL", "NOISE"])
        merged.loc[mask, "label"] = merged.loc[mask, "call"].str.lower()
        merged.loc[mask, "confidence"] = merged.loc[mask, "confidence_y"]
        merged.loc[mask, "notes"] = merged.loc[mask, "reasoning"].fillna("")
        merged["annotated_at"] = merged["annotated_at"].fillna("")
        merged = merged.drop(columns=[c for c in ["confidence_x", "confidence_y", "call", "reasoning"] if c in merged.columns])
        merged.to_csv(paths["sample_csv"], index=False)
        print(f"Merged auto labels into {paths['sample_csv']}")


if __name__ == "__main__":
    main()
