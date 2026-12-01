"""Export fused per-cell JEPA embeddings.

A cell's full multi-channel stain panel is pooled into one profile (see
models/jepa.py:MarkerPool), so the export is now one row per cell rather
than one row per (cell,channel) pair.

Writes:
  out/jepa_embeddings.parquet          cell_id, img_<i>... (pooled+projected
                                        stain), rna_<i>... (projected GEX),
                                        emb_<i>... (concatenated fused embedding)
  out/marker_attention_weights.parquet cell_id, channel, weight — the pool
                                        head's per-marker attention weight
                                        for that cell, for inspecting which
                                        channels actually carried signal.

Usage:
  python export.py                # best.pt, all cells
  python export.py --split val
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from config import Config
from data import PerCellDataset, make_loader, split_by_cell
from models.jepa import KronosJEPA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="best.pt")
    ap.add_argument("--split", type=str, default="all", choices=["all", "train", "val"])
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)

    cfg = Config()
    train_df, val_df = split_by_cell(cfg)
    if args.split == "train":
        pairs = train_df
    elif args.split == "val":
        pairs = val_df
    else:
        pairs = pd.concat([train_df, val_df], ignore_index=True)

    probe = PerCellDataset(pairs.head(64), cfg)
    model = KronosJEPA(cfg, kronos_dim=probe.kronos_dim, scvi_dim=probe.scvi_dim,
                       n_channels=len(probe.channel_vocab)).to(cfg.device)
    ck = torch.load(cfg.ckpt_dir / args.ckpt, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    loader = make_loader(pairs, cfg, shuffle=False)
    print(f"[export] loaded {args.ckpt}; exporting {len(loader.dataset)} cells ({args.split})")

    idx_to_channel = probe.idx_to_channel
    zi_all, zr_all = [], []
    attn_rows: list[dict] = []
    cell_ids = loader.dataset.cell_ids
    row = 0
    with torch.no_grad():
        for k, chans, mask, s in loader:
            k = k.to(cfg.device, non_blocking=True)
            chans_d = chans.to(cfg.device, non_blocking=True)
            mask_d = mask.to(cfg.device, non_blocking=True)
            s = s.to(cfg.device, non_blocking=True)
            out = model(k, chans_d, mask_d, s)
            zi_all.append(out["z_img"].cpu())
            zr_all.append(out["z_rna"].cpu())

            attn = out["attn_weights"].cpu()
            for b in range(chans.shape[0]):
                cid = cell_ids[row + b]
                for c, m, w in zip(chans[b], mask[b], attn[b]):
                    if m:
                        attn_rows.append({
                            "cell_id": cid,
                            "channel": idx_to_channel.get(int(c), "?"),
                            "weight": float(w),
                        })
            row += chans.shape[0]

    zi = torch.cat(zi_all).numpy().astype(np.float32)
    zr = torch.cat(zr_all).numpy().astype(np.float32)

    df = pd.DataFrame({"cell_id": cell_ids})
    for i in range(zi.shape[1]):
        df[f"img_{i}"] = zi[:, i]
    for i in range(zr.shape[1]):
        df[f"rna_{i}"] = zr[:, i]
    fused = np.concatenate([zi, zr], axis=1)
    for i in range(fused.shape[1]):
        df[f"emb_{i}"] = fused[:, i]

    out_path = cfg.out(cfg.jepa_embeddings_file)
    df.to_parquet(out_path, index=False)
    print(f"[export] wrote {len(df)} rows x {df.shape[1]} cols -> {out_path}")

    attn_path = cfg.out("marker_attention_weights.parquet")
    pd.DataFrame(attn_rows).to_parquet(attn_path, index=False)
    print(f"[export] wrote {len(attn_rows)} rows -> {attn_path}")


if __name__ == "__main__":
    main()
