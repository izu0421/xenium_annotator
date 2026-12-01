"""Export aligned per-cell embeddings from a trained JEPA checkpoint.

Produces ``out/embeddings.parquet`` with one row per ``(cell_id, channel)`` and
columns ``img_0..img_{D-1}`` (protein/shape embedding), ``rna_0..rna_{D-1}``
(RNA embedding), and their mean ``emb_0..emb_{D-1}`` (fused aligned embedding).

The extraction helper ``compute_embeddings`` is reused by ``eval.py``.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from config import Config
from data import make_loader
from models.jepa import JEPA


@torch.no_grad()
def compute_embeddings(model: JEPA, loader, cfg: Config, amp_dtype) -> dict:
    """Return dict with stacked ``cell_id, channel, z_img, z_rna`` arrays."""
    model.eval()
    cell_ids, channels, z_imgs, z_rnas = [], [], [], []
    for img, chans, rna in loader:
        img = img.to(cfg.device, non_blocking=True)
        rna = rna.to(cfg.device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(img, chans, rna)
        z_imgs.append(out["z_img"].float().cpu())
        z_rnas.append(out["z_rna"].float().cpu())
        channels.extend(chans)
    return {
        "channel": channels,
        "z_img": torch.cat(z_imgs).numpy(),
        "z_rna": torch.cat(z_rnas).numpy(),
    }


def load_model(ckpt_path: str, cfg: Config) -> JEPA:
    model = JEPA(cfg).to(cfg.device)
    ck = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="checkpoint (default out/ckpt/best.pt)")
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    torch.cuda.set_device(args.gpu)
    from dataclasses import replace
    cfg = Config()
    if args.batch_size:
        cfg = replace(cfg, batch_size=args.batch_size)
    if args.num_workers is not None:
        cfg = replace(cfg, num_workers=args.num_workers)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    ckpt = args.ckpt or str(cfg.ckpt_dir / "best.pt")

    dfs = []
    if args.split in ("train", "all"):
        dfs.append(pd.read_parquet(cfg.out("train.parquet")))
    if args.split in ("val", "all"):
        dfs.append(pd.read_parquet(cfg.out("val.parquet")))
    pairs = pd.concat(dfs).reset_index(drop=True)

    model = load_model(ckpt, cfg)
    loader = make_loader(pairs, cfg, shuffle=False)
    emb = compute_embeddings(model, loader, cfg, amp_dtype)

    z_img, z_rna = emb["z_img"], emb["z_rna"]
    z_mean = (z_img + z_rna) / 2.0
    D = z_img.shape[1]
    out = pd.DataFrame({
        "cell_id": pairs["cell_id"].to_numpy()[: len(z_img)],
        "channel": emb["channel"],
    })
    for name, arr in (("img", z_img), ("rna", z_rna), ("emb", z_mean)):
        cols = pd.DataFrame(arr, columns=[f"{name}_{i}" for i in range(D)])
        out = pd.concat([out, cols], axis=1)

    dst = cfg.out("embeddings.parquet")
    out.to_parquet(dst, index=False)
    print(f"[embed] wrote {len(out)} rows x {out.shape[1]} cols -> {dst}")


if __name__ == "__main__":
    main()
