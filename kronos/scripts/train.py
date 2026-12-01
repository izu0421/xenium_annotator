"""Training loop for kronos-jepa — VICReg over frozen KRONOS + scVI embeddings.

Cheap by design: only two MLP projectors train, over cached vectors. A full
epoch is minutes, not hours.

Usage:
  python train.py --max-cells 512 --epochs 5    # smoke
  python train.py                               # full
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace

import torch

from config import Config
from data import PerCellDataset, make_loader, split_by_cell
from models.jepa import KronosJEPA


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--max-cells", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-auto-resume", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.max_cells:
        cfg = replace(cfg, max_cells=args.max_cells)
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    if args.batch_size is not None:
        cfg = replace(cfg, batch_size=args.batch_size)
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr)
    return cfg


def lr_at(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def validate(model: KronosJEPA, loader, cfg: Config, max_batches: int = 0) -> dict:
    """Retrieval-aware validation (same collapse-safe metrics as v1)."""
    model.eval()
    tot_loss, n = 0.0, 0
    zi_all, zr_all = [], []
    for bi, (k, chans, mask, s) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        k = k.to(cfg.device, non_blocking=True)
        chans = chans.to(cfg.device, non_blocking=True)
        mask = mask.to(cfg.device, non_blocking=True)
        s = s.to(cfg.device, non_blocking=True)
        out = model(k, chans, mask, s)
        bs = k.shape[0]
        tot_loss += float(out["loss"]) * bs
        n += bs
        zi_all.append(out["z_img"].cpu())
        zr_all.append(out["z_rna"].cpu())
    model.train()

    zi = torch.nn.functional.normalize(torch.cat(zi_all), dim=-1)
    zr = torch.nn.functional.normalize(torch.cat(zr_all), dim=-1)
    sim = zi @ zr.T
    N = sim.shape[0]
    eye = torch.eye(N, dtype=torch.bool)
    paired = sim.diag().mean().item()
    unpaired = sim[~eye].mean().item()
    r1_i2r = (sim.argmax(1) == torch.arange(N)).float().mean().item()
    r1_r2i = (sim.argmax(0) == torch.arange(N)).float().mean().item()
    return {
        "loss": tot_loss / max(1, n),
        "paired": paired,
        "unpaired": unpaired,
        "gap": paired - unpaired,
        "r1": 0.5 * (r1_i2r + r1_r2i),
    }


def save_ckpt(path, model, opt, step, epoch, best):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(),
        "step": step, "epoch": epoch, "best": best,
    }, tmp)
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)

    train_df, val_df = split_by_cell(cfg)
    # Probe dims once.
    probe = PerCellDataset(train_df.head(64), cfg)
    train_loader = make_loader(train_df, cfg, shuffle=True)
    val_loader = make_loader(val_df, cfg, shuffle=False)
    print(f"[train] {len(train_loader.dataset)} train / {len(val_loader.dataset)} val cells; "
          f"kronos_dim={probe.kronos_dim} scvi_dim={probe.scvi_dim}")

    model = KronosJEPA(cfg, kronos_dim=probe.kronos_dim, scvi_dim=probe.scvi_dim,
                       n_channels=len(probe.channel_vocab)).to(cfg.device)
    opt = torch.optim.AdamW(
        model.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = len(train_loader) * cfg.epochs
    warmup = int(total_steps * cfg.warmup_frac)

    ckpt_dir = cfg.ckpt_dir
    resume_path = args.resume
    if resume_path is None and not args.no_auto_resume and (ckpt_dir / "last.pt").exists():
        resume_path = str(ckpt_dir / "last.pt")

    start_epoch, gstep, best = 0, 0, -math.inf
    if resume_path:
        ck = torch.load(resume_path, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, gstep, best = ck["epoch"], ck["step"], ck["best"]
        print(f"[train] resumed from {resume_path} @ epoch {start_epoch} (best_r1={best:.4f})")

    def checkpoint_and_val(epoch, do_val=True):
        nonlocal best
        save_ckpt(ckpt_dir / "last.pt", model, opt, gstep, epoch, best)
        if not do_val:
            return
        val = validate(model, val_loader, cfg, max_batches=50)
        print(f"[val e{epoch} s{gstep}] loss={val['loss']:.4f} r1={val['r1']:.4f} "
              f"gap={val['gap']:.4f}", flush=True)
        if val["r1"] > best:
            best = val["r1"]
            save_ckpt(ckpt_dir / "best.pt", model, opt, gstep, epoch, best)
            print(f"[train] new best val r1 {best:.4f} -> {ckpt_dir/'best.pt'}")

    model.train()
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        for k, chans, mask, s in train_loader:
            k = k.to(cfg.device, non_blocking=True)
            chans = chans.to(cfg.device, non_blocking=True)
            mask = mask.to(cfg.device, non_blocking=True)
            s = s.to(cfg.device, non_blocking=True)
            out = model(k, chans, mask, s)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            lr = lr_at(gstep, total_steps, warmup, cfg.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), cfg.grad_clip)
            opt.step()
            gstep += 1

            if gstep % cfg.log_every == 0:
                print(f"[e{epoch} s{gstep}/{total_steps}] loss={out['loss']:.4f} "
                      f"contrastive={out['contrastive']:.4f} std={out['std']:.4f} "
                      f"cov={out['cov']:.4f} align={out['align']:.4f} lr={lr:.2e}", flush=True)
            if cfg.ckpt_every_steps and gstep % cfg.ckpt_every_steps == 0:
                checkpoint_and_val(
                    epoch, do_val=bool(cfg.val_every_steps) and gstep % cfg.val_every_steps == 0)

        checkpoint_and_val(epoch, do_val=True)
        print(f"[train] epoch {epoch} done in {time.time()-t0:.1f}s")

    print(f"[train] finished; best val r1 = {best:.4f}")


if __name__ == "__main__":
    main()
