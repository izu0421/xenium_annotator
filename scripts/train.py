"""Training loop for jepa — cross-modal JEPA finetune of Qwen2.5-VL + RNA MLP.

Features: bf16 AMP, gradient accumulation, cosine LR with warmup, EMA-momentum
ramp, checkpoint save/resume, a validation loop, and a collapse monitor
(embedding std + cross-modal alignment).

Usage:
  # smoke run on 512 cells
  python train.py --max-cells 512 --epochs 2 --batch-size 16
  # full run
  python train.py
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace

import torch

from qwen.scripts.config import Config
from qwen.scripts.data import make_loader, split_by_cell
from qwen.scripts.models.jepa import JEPA


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--max-cells", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--vicreg", type=float, default=None)
    p.add_argument("--align", type=float, default=None, dest="align_lambda")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-auto-resume", action="store_true",
                   help="do not auto-resume from out/ckpt/last.pt")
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
    if args.num_workers is not None:
        cfg = replace(cfg, num_workers=args.num_workers)
    if args.vicreg is not None:
        cfg = replace(cfg, vicreg_lambda=args.vicreg)
    if args.align_lambda is not None:
        cfg = replace(cfg, align_lambda=args.align_lambda)
    return cfg


def lr_at(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * prog))


def momentum_at(step: int, total: int, m0: float, m1: float) -> float:
    return m1 - (m1 - m0) * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total)))


@torch.no_grad()
def validate(model: JEPA, loader, cfg: Config, amp_dtype, max_batches: int = 0) -> dict:
    """Collapse-aware validation.

    Beyond the loss, we compute the metrics that distinguish *learning* from
    *collapse*: the gap between paired and UNPAIRED cross-modal cosine, and
    retrieval recall@1. Paired-cos alone saturates at ~1 under collapse, so it
    must never be used on its own to pick the best checkpoint.
    """
    model.eval()
    tot = {"loss": 0.0, "align": 0.0, "std_img": 0.0, "std_rna": 0.0}
    n = 0
    zi_all, zr_all = [], []
    for bi, (img, chans, rna) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        img = img.to(cfg.device, non_blocking=True)
        rna = rna.to(cfg.device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(img, chans, rna)
        bs = img.shape[0]
        for k in tot:
            tot[k] += float(out[k]) * bs
        n += bs
        zi_all.append(out["z_img"].float().cpu())
        zr_all.append(out["z_rna"].float().cpu())
    model.train()

    res = {k: v / max(1, n) for k, v in tot.items()}
    zi = torch.nn.functional.normalize(torch.cat(zi_all), dim=-1)
    zr = torch.nn.functional.normalize(torch.cat(zr_all), dim=-1)
    sim = zi @ zr.T                                   # [N, N]
    N = sim.shape[0]
    eye = torch.eye(N, dtype=torch.bool)
    paired = sim.diag().mean().item()
    unpaired = sim[~eye].mean().item()
    r1_i2r = (sim.argmax(1) == torch.arange(N)).float().mean().item()
    r1_r2i = (sim.argmax(0) == torch.arange(N)).float().mean().item()
    res["paired"] = paired
    res["unpaired"] = unpaired
    res["gap"] = paired - unpaired          # ~0 => collapse; large => learning
    res["r1"] = 0.5 * (r1_i2r + r1_r2i)     # mean retrieval recall@1
    return res


def save_ckpt(path, model, opt, step, epoch, best):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(),
        "step": step, "epoch": epoch, "best": best,
    }, tmp)
    tmp.replace(path)          # atomic: a kill mid-save never corrupts the ckpt


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16

    train_df, val_df = split_by_cell(cfg)
    train_loader = make_loader(train_df, cfg, shuffle=True)
    val_loader = make_loader(val_df, cfg, shuffle=False)
    print(f"[train] {len(train_df)} train / {len(val_df)} val pairs; "
          f"{len(train_loader)} steps/epoch")

    model = JEPA(cfg).to(cfg.device)
    opt = torch.optim.AdamW(
        model.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = int(total_steps * cfg.warmup_frac)

    ckpt_dir = cfg.ckpt_dir
    # Auto-resume from last.pt unless an explicit --resume path is given.
    resume_path = args.resume
    if resume_path is None and not args.no_auto_resume and (ckpt_dir / "last.pt").exists():
        resume_path = str(ckpt_dir / "last.pt")

    # ``best`` now tracks retrieval recall@1 (higher is better). Picking best by
    # val LOSS was collapse-blind — collapse minimises the loss too.
    start_epoch, gstep, best = 0, 0, -math.inf
    if resume_path:
        ck = torch.load(resume_path, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, gstep, best = ck["epoch"], ck["step"], ck["best"]
        print(f"[train] resumed from {resume_path} @ epoch {start_epoch} step {gstep} "
              f"(best_r1={best:.4f})")

    def checkpoint_and_val(epoch, do_val=True):
        nonlocal best
        save_ckpt(ckpt_dir / "last.pt", model, opt, gstep, epoch, best)
        if not do_val:
            return
        # Quick val on a subset for the periodic best-ckpt check.
        val = validate(model, val_loader, cfg, amp_dtype, max_batches=50)
        print(f"[val e{epoch} s{gstep}] loss={val['loss']:.4f} r1={val['r1']:.4f} "
              f"gap={val['gap']:.4f} paired={val['paired']:.4f} "
              f"unpaired={val['unpaired']:.4f} std_img={val['std_img']:.4f} "
              f"std_rna={val['std_rna']:.4f}", flush=True)
        if val["r1"] > best:
            best = val["r1"]
            save_ckpt(ckpt_dir / "best.pt", model, opt, gstep, epoch, best)
            print(f"[train] new best val r1 {best:.4f} -> {ckpt_dir/'best.pt'}")

    model.train()
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for it, (img, chans, rna) in enumerate(train_loader):
            img = img.to(cfg.device, non_blocking=True)
            rna = rna.to(cfg.device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(img, chans, rna)
                loss = out["loss"] / cfg.grad_accum
            loss.backward()

            if (it + 1) % cfg.grad_accum == 0:
                lr = lr_at(gstep, total_steps, warmup, cfg.lr)
                for g in opt.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(
                    model.trainable_parameters(), cfg.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                m = momentum_at(gstep, total_steps,
                                cfg.ema_momentum, cfg.ema_momentum_final)
                model.ema_update(m)
                gstep += 1

                if gstep % cfg.log_every == 0:
                    print(f"[e{epoch} s{gstep}/{total_steps}] "
                          f"loss={out['loss']:.4f} A={out['loss_a']:.4f} "
                          f"B={out['loss_b']:.4f} algn={out['align_loss']:.4f} "
                          f"vic={out['vicreg']:.4f} cos={out['align']:.4f} "
                          f"std_img={out['std_img']:.4f} std_rna={out['std_rna']:.4f} "
                          f"lr={lr:.2e} m={m:.4f}", flush=True)

                # Mid-epoch resumable checkpoint (+ periodic val) so a kill on
                # the shared GPUs never wipes more than ckpt_every_steps of work.
                if cfg.ckpt_every_steps and gstep % cfg.ckpt_every_steps == 0:
                    do_val = bool(cfg.val_every_steps) and gstep % cfg.val_every_steps == 0
                    checkpoint_and_val(epoch, do_val=do_val)

        val = validate(model, val_loader, cfg, amp_dtype, max_batches=50)
        dt = time.time() - t0
        print(f"[val e{epoch}] loss={val['loss']:.4f} r1={val['r1']:.4f} "
              f"gap={val['gap']:.4f} paired={val['paired']:.4f} "
              f"unpaired={val['unpaired']:.4f} std_img={val['std_img']:.4f} "
              f"std_rna={val['std_rna']:.4f} ({dt:.1f}s)", flush=True)

        save_ckpt(ckpt_dir / "last.pt", model, opt, gstep, epoch + 1, best)
        if val["r1"] > best:
            best = val["r1"]
            save_ckpt(ckpt_dir / "best.pt", model, opt, gstep, epoch + 1, best)
            print(f"[train] new best val r1 {best:.4f} -> {ckpt_dir/'best.pt'}")

    print("[train] done.")


if __name__ == "__main__":
    main()
