"""Image/shape encoder — Qwen2.5-VL vision tower + LoRA + projection.

The protein/shape view is a 2-channel ``[DAPI, protein]`` crop. We:
  1. stack it to 3 channels (``[DAPI, protein, mean]``) and CLIP-normalise,
  2. patchify into Qwen2.5-VL's packed ``(flatten_patches, grid_thw)`` format,
  3. run the (LoRA-adapted, otherwise frozen) vision transformer,
  4. mean-pool the merged patch tokens and project to the shared ``D``-dim space.

Only the LoRA adapters, the 2→3 stem (if learned), and the projection head are
trainable; the pretrained vision weights are frozen.

Note: the channel/marker name is available to the JEPA wrapper for logging and
future text-conditioning; v1 uses the vision tower alone (see plan.md).
"""
from __future__ import annotations

import glob

import torch
import torch.nn as nn
import torch.nn.functional as F

# CLIP normalisation stats the Qwen image processor uses.
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _resolve_snapshot(model_id: str, cache_dir: str) -> str:
    """Return the local snapshot dir for a cached HF model id."""
    safe = "models--" + model_id.replace("/", "--")
    hits = glob.glob(f"{cache_dir}/{safe}/snapshots/*/config.json")
    if not hits:
        return model_id  # fall back to hub id
    return hits[0].rsplit("/", 1)[0]


class ImageEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import Qwen2_5_VLForConditionalGeneration

        self.cfg = cfg
        path = _resolve_snapshot(cfg.qwen_model, str(cfg.hf_cache_dir))
        dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16

        full = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=dtype, low_cpu_mem_usage=True)
        # transformers>=5 nests the tower at ``model.model.visual``; older
        # versions expose ``model.visual``.
        self.visual = getattr(full, "visual", None) or full.model.visual
        # Free the language model — we only need the vision tower.
        del full

        vc = self.visual.config
        self.patch_size = vc.patch_size
        self.merge_size = vc.spatial_merge_size
        self.temporal_patch_size = getattr(vc, "temporal_patch_size", 2)
        vision_out = vc.out_hidden_size

        # Gradient checkpointing on the vision tower trades compute for a large
        # activation-memory saving (essential at 448px / 1024 patches on the
        # shared, oversubscribed GPUs).
        if getattr(cfg, "grad_checkpoint", True):
            try:
                self.visual.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception as e:
                print(f"[image_encoder] grad checkpointing unavailable: {e}")

        if cfg.freeze_vision_base:
            for p in self.visual.parameters():
                p.requires_grad_(False)

        self._apply_lora()

        # 2->3 channel stem.
        self.stem_mode = cfg.stem
        if cfg.stem == "conv":
            self.stem = nn.Conv2d(2, 3, kernel_size=1)
        else:
            self.stem = None

        self.register_buffer(
            "clip_mean", torch.tensor(_CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "clip_std", torch.tensor(_CLIP_STD).view(1, 3, 1, 1), persistent=False)

        # The pooled feature dim can differ from ``out_hidden_size`` depending on
        # the transformers version / merger layout, so infer it lazily. A final
        # LayerNorm pins embeddings to a fixed-norm shell and fights VICReg's
        # variance term, so it's optional (off by default; see config).
        proj_layers = [nn.LazyLinear(cfg.embed_dim)]
        if getattr(cfg, "proj_final_norm", False):
            proj_layers.append(nn.LayerNorm(cfg.embed_dim))
        self.proj = nn.Sequential(*proj_layers)
        self.l2_normalize = cfg.l2_normalize

    def _apply_lora(self) -> None:
        from peft import LoraConfig, get_peft_model

        # Qwen2.5-VL vision attention uses fused ``qkv`` + ``proj``.
        lora_cfg = LoraConfig(
            r=self.cfg.lora_rank,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            target_modules=list(self.cfg.lora_targets),
            bias="none",
        )
        self.visual = get_peft_model(self.visual, lora_cfg)

    # ── image -> Qwen packed patches ─────────────────────────────────────────
    def _to_three_channel(self, x: torch.Tensor) -> torch.Tensor:
        """[B,2,S,S] -> [B,3,S,S], CLIP-normalised."""
        if self.stem is not None:
            x = self.stem(x)
        else:
            mean = x.mean(dim=1, keepdim=True)
            x = torch.cat([x, mean], dim=1)
        return (x - self.clip_mean) / self.clip_std

    def _patchify(self, x: torch.Tensor):
        """[B,3,S,S] -> (flatten_patches [B*L, C*tp*p*p], grid_thw [B,3]).

        Mirrors Qwen2VLImageProcessor's packing so the vision tower sees the
        same layout it was trained on.
        """
        B, C, H, W = x.shape
        p, m, tp = self.patch_size, self.merge_size, self.temporal_patch_size
        gh, gw = H // p, W // p
        # Repeat along temporal dim to reach temporal_patch_size.
        x = x.unsqueeze(1).repeat(1, tp, 1, 1, 1)          # [B, tp, C, H, W]
        x = x.reshape(B, 1, tp, C, gh // m, m, p, gw // m, m, p)
        x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        flatten = x.reshape(B * gh * gw, C * tp * p * p)
        grid_thw = torch.tensor([[1, gh, gw]] * B, device=x.device)
        return flatten, grid_thw, (gh * gw) // (m * m)

    def forward(self, images: torch.Tensor, channels=None,
                normalize: bool | None = None) -> torch.Tensor:
        x = self._to_three_channel(images)
        flatten, grid_thw, tokens_per_img = self._patchify(x)
        flatten = flatten.to(next(self.visual.parameters()).dtype)
        feats = self.visual(flatten, grid_thw=grid_thw)     # [B*tokens, out_hidden]
        if hasattr(feats, "last_hidden_state"):
            feats = feats.last_hidden_state
        elif isinstance(feats, (tuple, list)):
            feats = feats[0]
        feats = feats.reshape(images.shape[0], tokens_per_img, -1)
        pooled = feats.mean(dim=1) if self.cfg.vision_pool == "mean" else feats[:, 0]
        z = self.proj(pooled.float())
        do_norm = self.l2_normalize if normalize is None else normalize
        if do_norm:
            z = F.normalize(z, dim=-1)
        return z


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from qwen.scripts.config import Config

    cfg = Config()
    enc = ImageEncoder(cfg).to("cuda")
    x = torch.rand(2, 2, cfg.image_size, cfg.image_size, device="cuda")
    z = enc(x, ["CD8A", "CD4"])
    trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    total = sum(p.numel() for p in enc.parameters())
    print(f"[image_encoder] out={tuple(z.shape)} norm={z.norm(dim=-1).mean():.3f}")
    print(f"[image_encoder] trainable={trainable/1e6:.2f}M / total={total/1e6:.1f}M")
    assert z.shape == (2, cfg.embed_dim)
    print("OK")
