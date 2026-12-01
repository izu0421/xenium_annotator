"""Quick collapse/alignment diagnostic on a small val subset.

Loads a checkpoint, embeds N val pairs, and reports the metrics that actually
distinguish *learning* from *collapse*:
  * retrieval recall@k (img->rna, rna->image)   -- chance ~= k/N
  * mean paired alignment cos(z_img, z_rna)       -- saturates ~1 under collapse
  * mean OFF-diagonal cos (unpaired)              -- ~1 => collapse, ~0 => healthy
  * effective rank of each modality's embeddings  -- ~1 => collapse
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from qwen.scripts.config import Config
from qwen.scripts.data import make_loader
from qwen.scripts.embed import compute_embeddings, load_model


def eff_rank(z: np.ndarray) -> float:
    zc = z - z.mean(0, keepdims=True)
    cov = zc.T @ zc / max(1, len(z) - 1)
    ev = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def recall(a: np.ndarray, b: np.ndarray, ks=(1, 5, 10)) -> dict:
    A = F.normalize(torch.from_numpy(a), dim=-1)
    B = F.normalize(torch.from_numpy(b), dim=-1)
    sim = A @ B.T
    n = sim.shape[0]
    ranks = sim.argsort(dim=1, descending=True)
    gt = torch.arange(n).view(-1, 1)
    return {k: (ranks[:, :k] == gt).any(1).float().mean().item() for k in ks}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    torch.cuda.set_device(args.gpu)
    cfg = replace(Config(), batch_size=args.batch_size, num_workers=4)
    ckpt = args.ckpt or str(cfg.ckpt_dir / "best.pt")

    val_df = pd.read_parquet(cfg.out("val.parquet")).sample(
        n=args.n, random_state=0).reset_index(drop=True)
    print(f"[diag] ckpt={ckpt}  N={len(val_df)}")

    model = load_model(ckpt, cfg)
    amp = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    emb = compute_embeddings(model, make_loader(val_df, cfg, shuffle=False), cfg, amp)
    zi, zr = emb["z_img"], emb["z_rna"]

    A = F.normalize(torch.from_numpy(zi), dim=-1)
    B = F.normalize(torch.from_numpy(zr), dim=-1)
    sim = (A @ B.T).numpy()
    n = len(zi)
    diag = np.diag(sim)
    off = sim[~np.eye(n, dtype=bool)]

    # within-modality self-similarity (are DIFFERENT cells distinguishable?)
    sii = (A @ A.T).numpy()[~np.eye(n, dtype=bool)]
    srr = (B @ B.T).numpy()[~np.eye(n, dtype=bool)]

    print(f"[diag] paired cos (diag)      mean={diag.mean():.4f} std={diag.std():.4f}")
    print(f"[diag] unpaired cos (off-diag) mean={off.mean():.4f} std={off.std():.4f}")
    print(f"[diag]   -> gap (diag-off) = {diag.mean()-off.mean():.4f}  "
          f"(large gap => real alignment; ~0 => collapse)")
    print(f"[diag] img-img off-diag cos mean={sii.mean():.4f} "
          f"(->1 = all images identical)")
    print(f"[diag] rna-rna off-diag cos mean={srr.mean():.4f} "
          f"(->1 = all rna identical)")
    print(f"[diag] eff-rank img={eff_rank(zi):.2f} rna={eff_rank(zr):.2f} "
          f"(max {zi.shape[1]})")
    i2r, r2i = recall(zi, zr), recall(zr, zi)
    print(f"[diag] recall img->rna R@1={i2r[1]:.3f} R@5={i2r[5]:.3f} R@10={i2r[10]:.3f}"
          f"  (chance R@1={1/n:.4f})")
    print(f"[diag] recall rna->img R@1={r2i[1]:.3f} R@5={r2i[5]:.3f} R@10={r2i[10]:.3f}")


if __name__ == "__main__":
    main()
