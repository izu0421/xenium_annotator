"""Evaluation for kronos-jepa: retrieval recall@k, alignment gap, UMAP.

Usage:
  python eval.py                 # uses out/ckpt/best.pt
  python eval.py --ckpt last.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from config import Config
from data import PerCellDataset, make_loader, split_by_cell
from models.jepa import KronosJEPA


@torch.no_grad()
def embed_split(model: KronosJEPA, loader, cfg: Config, idx_to_channel: dict[int, str]):
    """Embed every cell; also aggregate per-marker attention-weight stats
    (which channels the pooling head actually leaned on) and each cell's
    single most-attended marker, for inspecting what carries signal."""
    model.eval()
    zi_all, zr_all, dominant_all = [], [], []
    weight_sum: dict[str, float] = {}
    weight_n: dict[str, int] = {}
    for k, chans, mask, s in loader:
        k = k.to(cfg.device, non_blocking=True)
        chans_d = chans.to(cfg.device, non_blocking=True)
        mask_d = mask.to(cfg.device, non_blocking=True)
        s = s.to(cfg.device, non_blocking=True)
        out = model(k, chans_d, mask_d, s)
        zi_all.append(out["z_img"].cpu())
        zr_all.append(out["z_rna"].cpu())

        attn = out["attn_weights"].cpu()  # [B, C]
        for b in range(chans.shape[0]):
            valid = mask[b]
            names = [idx_to_channel.get(int(c), "?") for c in chans[b][valid]]
            for name, w in zip(names, attn[b][valid]):
                weight_sum[name] = weight_sum.get(name, 0.0) + float(w)
                weight_n[name] = weight_n.get(name, 0) + 1
            dom = int(attn[b][valid].argmax())
            dominant_all.append(names[dom])

    zi = torch.nn.functional.normalize(torch.cat(zi_all), dim=-1)
    zr = torch.nn.functional.normalize(torch.cat(zr_all), dim=-1)
    marker_attn = {name: weight_sum[name] / weight_n[name] for name in weight_sum}
    return zi, zr, marker_attn, dominant_all


def recall_at_k(sim: torch.Tensor, ks=(1, 5, 10)) -> dict:
    N = sim.shape[0]
    ranks_i2r = (sim.argsort(dim=1, descending=True) ==
                 torch.arange(N)[:, None]).float().argmax(dim=1)
    ranks_r2i = (sim.T.argsort(dim=1, descending=True) ==
                 torch.arange(N)[:, None]).float().argmax(dim=1)
    out = {}
    for k in ks:
        out[f"r{k}_i2r"] = (ranks_i2r < k).float().mean().item()
        out[f"r{k}_r2i"] = (ranks_r2i < k).float().mean().item()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="best.pt")
    ap.add_argument("--max-pairs", type=int, default=20000)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)

    cfg = Config()
    _, val_df = split_by_cell(cfg)
    # --max-pairs subsamples the (cell,channel) index before grouping into
    # cells, so some cells may end up with a random subset of their panel
    # (handled fine by masking) — this just bounds eval cost.
    if args.max_pairs and len(val_df) > args.max_pairs:
        val_df = val_df.sample(args.max_pairs, random_state=cfg.seed).reset_index(drop=True)

    probe = PerCellDataset(val_df.head(64), cfg)
    model = KronosJEPA(cfg, kronos_dim=probe.kronos_dim, scvi_dim=probe.scvi_dim,
                       n_channels=len(probe.channel_vocab)).to(cfg.device)
    ck = torch.load(cfg.ckpt_dir / args.ckpt, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"[eval] loaded {args.ckpt} (step {ck['step']})")

    loader = make_loader(val_df, cfg, shuffle=False)
    zi, zr, marker_attn, dominant = embed_split(model, loader, cfg, probe.idx_to_channel)
    sim = zi @ zr.T
    N = sim.shape[0]
    eye = torch.eye(N, dtype=torch.bool)
    paired = sim.diag().mean().item()
    unpaired = sim[~eye].mean().item()
    print(f"[eval] N={N} cells paired={paired:.4f} unpaired={unpaired:.4f} "
          f"gap={paired-unpaired:.4f}")
    for k, v in recall_at_k(sim).items():
        print(f"[eval] {k} = {v:.4f}")

    print("[eval] mean attention weight by marker (which channels the pool "
          "head leaned on; uniform baseline ~= 1/mean_channels_per_cell):")
    for name, w in sorted(marker_attn.items(), key=lambda kv: -kv[1]):
        print(f"    {name:12s} {w:.4f}")

    # UMAP of fused per-cell embeddings, coloured by each cell's single
    # most-attended marker (diagnostic: do UMAP clusters track which
    # channel the model leaned on?).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap

        fused = torch.cat([zi, zr], dim=1).numpy()
        emb2 = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=cfg.seed).fit_transform(fused)
        chan_list = sorted(set(dominant))
        cmap = plt.get_cmap("tab20", len(chan_list))
        fig, ax = plt.subplots(figsize=(9, 8))
        for i, ch in enumerate(chan_list):
            m = np.array([c == ch for c in dominant])
            ax.scatter(emb2[m, 0], emb2[m, 1], s=2, color=cmap(i), label=ch, alpha=0.6)
        ax.legend(markerscale=4, fontsize=6, ncol=2, title="dominant marker")
        ax.set_title("kronos-jepa fused per-cell embeddings (val)")
        out_png = cfg.out("umap.png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"[eval] UMAP -> {out_png}")
    except Exception as e:
        print(f"[eval] UMAP skipped: {e}")


if __name__ == "__main__":
    main()
