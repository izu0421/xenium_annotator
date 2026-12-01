"""Quick playground for a trained JEPA checkpoint.

Samples a manageable subset of val pairs, embeds them, and reports:
  * cross-modal retrieval recall@k (img<->rna),
  * mean paired cosine alignment,
  * per-channel embedding separability (silhouette-ish: does the fused
    embedding cluster by protein channel?),
  * a UMAP coloured by channel.

Usage:
  python play.py --n 2000 --gpu 2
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
from qwen.scripts.eval import effective_rank, maybe_umap, retrieval_recall


def per_channel_alignment(z_img, z_rna, channels) -> pd.DataFrame:
    a = F.normalize(torch.from_numpy(z_img), dim=-1)
    b = F.normalize(torch.from_numpy(z_rna), dim=-1)
    cos = F.cosine_similarity(a, b, dim=-1).numpy()
    df = pd.DataFrame({"channel": channels, "align": cos})
    return df.groupby("channel")["align"].agg(["mean", "count"]).sort_values("mean")


def channel_centroid_sep(z, channels) -> float:
    """Fraction of variance explained by channel means (between/total)."""
    z = z - z.mean(0, keepdims=True)
    total = (z ** 2).sum()
    chans = np.array(channels)
    between = 0.0
    for ch in set(chans):
        m = chans == ch
        mu = z[m].mean(0)
        between += m.sum() * (mu ** 2).sum()
    return float(between / (total + 1e-9))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--n", type=int, default=2000, help="val pairs to sample")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-umap", action="store_true")
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()

    torch.cuda.set_device(args.gpu)
    cfg = Config()
    cfg = replace(cfg, batch_size=args.batch_size, num_workers=args.num_workers)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    ckpt = args.ckpt or str(cfg.ckpt_dir / "best.pt")

    val_df = pd.read_parquet(cfg.out("val.parquet"))
    if args.n and args.n < len(val_df):
        val_df = val_df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    print(f"[play] ckpt={ckpt}")
    print(f"[play] sampled {len(val_df)} val pairs, {val_df['channel'].nunique()} channels")

    model = load_model(ckpt, cfg)
    loader = make_loader(val_df, cfg, shuffle=False)
    emb = compute_embeddings(model, loader, cfg, amp_dtype)
    z_img, z_rna = emb["z_img"], emb["z_rna"]
    chans = emb["channel"]
    z_mean = (z_img + z_rna) / 2.0

    align = float(F.cosine_similarity(
        F.normalize(torch.from_numpy(z_img), dim=-1),
        F.normalize(torch.from_numpy(z_rna), dim=-1), dim=-1).mean())
    i2r = retrieval_recall(z_img, z_rna)
    r2i = retrieval_recall(z_rna, z_img)

    print(f"\n[play] N={len(z_img)}")
    print(f"[play] mean paired cosine alignment: {align:+.4f}")
    print(f"[play] random-chance R@1 ≈ {1.0/len(z_img):.4f}")
    print(f"[play] retrieval recall@k")
    print(f"        image->rna : R@1={i2r[1]:.3f} R@5={i2r[5]:.3f} R@10={i2r[10]:.3f}")
    print(f"        rna->image : R@1={r2i[1]:.3f} R@5={r2i[5]:.3f} R@10={r2i[10]:.3f}")
    print(f"[play] eff-rank  img={effective_rank(z_img):.1f} "
          f"rna={effective_rank(z_rna):.1f} fused={effective_rank(z_mean):.1f} "
          f"(max {z_img.shape[1]})")
    print(f"[play] channel separability (between/total var):")
    print(f"        img={channel_centroid_sep(z_img, chans):.3f} "
          f"rna={channel_centroid_sep(z_rna, chans):.3f} "
          f"fused={channel_centroid_sep(z_mean, chans):.3f}")

    print(f"\n[play] per-channel paired alignment:")
    print(per_channel_alignment(z_img, z_rna, chans).to_string(
        float_format=lambda x: f"{x:+.4f}"))

    if not args.no_umap:
        maybe_umap(z_mean, chans, cfg.out("umap_play.png"))
        print(f"\n[play] wrote {cfg.out('umap_play.png')}")


if __name__ == "__main__":
    main()
