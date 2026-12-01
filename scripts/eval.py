"""Evaluate a trained JEPA checkpoint.

Metrics on the validation split:
  * cross-modal **retrieval recall@{1,5,10}** (image → rna and rna → image),
  * mean cosine **alignment** between paired image/rna embeddings,
  * embedding **collapse** monitors (per-dim std, effective rank),
  * a **UMAP** of the fused embeddings coloured by protein channel (and by
    aaran SIGNAL/NOISE if a matrix is available).
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import Config
from data import make_loader
from embed import compute_embeddings, load_model


def retrieval_recall(z_a: np.ndarray, z_b: np.ndarray, ks=(1, 5, 10)) -> dict:
    """Recall@k retrieving the paired b-embedding for each a-embedding."""
    a = F.normalize(torch.from_numpy(z_a), dim=-1)
    b = F.normalize(torch.from_numpy(z_b), dim=-1)
    sim = a @ b.T                                   # [N, N]
    n = sim.shape[0]
    ranks = sim.argsort(dim=1, descending=True)
    gt = torch.arange(n).view(-1, 1)
    out = {}
    for k in ks:
        hit = (ranks[:, :k] == gt).any(dim=1).float().mean().item()
        out[k] = hit
    return out


def effective_rank(z: np.ndarray) -> float:
    """Entropy-based effective rank of the embedding covariance (collapse ↓)."""
    zc = z - z.mean(0, keepdims=True)
    cov = zc.T @ zc / max(1, len(z) - 1)
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 1e-12, None)
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def maybe_umap(z: np.ndarray, channels, dst) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap
    except ImportError:
        print("[eval] umap/matplotlib not available; skipping UMAP")
        return
    emb2d = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(z)
    chans = np.array(channels)
    uniq = sorted(set(chans))
    cmap = plt.get_cmap("tab20")
    plt.figure(figsize=(9, 8))
    for i, ch in enumerate(uniq):
        m = chans == ch
        plt.scatter(emb2d[m, 0], emb2d[m, 1], s=4, color=cmap(i % 20), label=ch)
    plt.legend(markerscale=3, fontsize=7, ncol=2, loc="best")
    plt.title("JEPA fused embeddings (UMAP), coloured by channel")
    plt.tight_layout()
    plt.savefig(dst, dpi=130)
    print(f"[eval] wrote {dst}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--no-umap", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    torch.cuda.set_device(args.gpu)
    cfg = Config()
    if args.batch_size:
        cfg = replace(cfg, batch_size=args.batch_size)
    if args.num_workers is not None:
        cfg = replace(cfg, num_workers=args.num_workers)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    ckpt = args.ckpt or str(cfg.ckpt_dir / "best.pt")

    val_df = pd.read_parquet(cfg.out("val.parquet"))
    model = load_model(ckpt, cfg)
    loader = make_loader(val_df, cfg, shuffle=False)
    emb = compute_embeddings(model, loader, cfg, amp_dtype)
    z_img, z_rna = emb["z_img"], emb["z_rna"]

    align = float(F.cosine_similarity(
        F.normalize(torch.from_numpy(z_img), dim=-1),
        F.normalize(torch.from_numpy(z_rna), dim=-1), dim=-1).mean())

    i2r = retrieval_recall(z_img, z_rna)
    r2i = retrieval_recall(z_rna, z_img)

    print(f"[eval] N={len(z_img)} pairs")
    print(f"[eval] mean cosine alignment: {align:.4f}")
    print("[eval] retrieval recall@k:")
    print(f"        image->rna : R@1={i2r[1]:.3f} R@5={i2r[5]:.3f} R@10={i2r[10]:.3f}")
    print(f"        rna->image : R@1={r2i[1]:.3f} R@5={r2i[5]:.3f} R@10={r2i[10]:.3f}")
    print(f"[eval] eff-rank  img={effective_rank(z_img):.1f} "
          f"rna={effective_rank(z_rna):.1f} (max {z_img.shape[1]})")

    if not args.no_umap:
        z_mean = (z_img + z_rna) / 2.0
        maybe_umap(z_mean, emb["channel"], cfg.out("umap.png"))


if __name__ == "__main__":
    main()
