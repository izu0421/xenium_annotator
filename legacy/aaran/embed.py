"""Step 4a — embed polygon crops with the SubCell ViT-MAE encoder.

Ported from spacetypist.embed.  Each crop is a 2-page TIF
(page 0 = DAPI, page 1 = protein) produced by ``aaran.segment``.  The encoder
takes a 2-channel [dapi, protein] tensor at 448px and a GatedAttentionPooler
produces a 1536-dim embedding.

Fallback (no checkpoint): HuggingFace ``facebook/vit-mae-base`` 3-channel, 768-dim.

Output: ``<out_dir>/embeddings.parquet``
    cell_id | channel | crop_path | emb_0 … emb_D
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, ViTMAEConfig, ViTMAEModel

from .config import Config

EMB_FILE = "embeddings.parquet"

_SUBCELL_KEY_REMAP = [
    (r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query\.', r'layers.\1.attention.q_proj.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key\.',   r'layers.\1.attention.k_proj.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value\.', r'layers.\1.attention.v_proj.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.',    r'layers.\1.attention.o_proj.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.',         r'layers.\1.mlp.fc1.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.output\.dense\.',               r'layers.\1.mlp.fc2.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.layernorm_before\.',            r'layers.\1.layernorm_before.'),
    (r'^encoder\.encoder\.layer\.(\d+)\.layernorm_after\.',             r'layers.\1.layernorm_after.'),
    (r'^encoder\.embeddings\.',                                         r'embeddings.'),
    (r'^encoder\.layernorm\.',                                          r'layernorm.'),
]


def _remap_subcell_enc(raw_sd: dict) -> dict:
    out = {}
    for k, v in raw_sd.items():
        for pat, rep in _SUBCELL_KEY_REMAP:
            new, n = re.subn(pat, rep, k)
            if n:
                out[new] = v
                break
    return out


class GatedAttentionPooler(nn.Module):
    """SubCell GatedAttentionPooler (2 heads, dim 768 -> 1536-dim output)."""

    def __init__(self, dim: int = 768, int_dim: int = 512, num_heads: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.attention_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, int_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, int_dim), nn.GELU())
        self.attention = nn.Linear(int_dim, num_heads)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor):
        v = self.attention_v(x)
        u = self.attention_u(x)
        attn = self.attention(v * u)
        attn = self.softmax(attn.permute(0, 2, 1))
        out = torch.bmm(attn, x)
        return out.reshape(out.shape[0], -1), attn


class SubCellEmbedder:
    def __init__(self, config: Config, device: str = "cuda"):
        self.device = device
        self.image_size = config.image_size
        if config.subcell_checkpoint:
            self._load_subcell(config)
        else:
            self._load_hf(config)

    def _load_subcell(self, config: Config) -> None:
        ckpt_path = Path(config.subcell_checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"SubCell checkpoint not found: {ckpt_path}")
        print(f"[embed] loading SubCell checkpoint: {ckpt_path.name}")
        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        vit_cfg = ViTMAEConfig(
            hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
            intermediate_size=3072, image_size=config.image_size, patch_size=16,
            num_channels=2, mask_ratio=0.0,
        )
        self.model = ViTMAEModel(vit_cfg).to(self.device).eval()
        self.model.load_state_dict(_remap_subcell_enc(raw_sd), strict=True)
        self.pool = GatedAttentionPooler(dim=768, int_dim=512, num_heads=2).to(self.device).eval()
        pool_sd = {k.removeprefix("pool_model."): v
                   for k, v in raw_sd.items() if k.startswith("pool_model.")}
        self.pool.load_state_dict(pool_sd, strict=True)
        self.processor = None
        self.n_channels = 2
        print(f"[embed] SubCell encoder loaded (2-ch, {config.image_size}px, 1536-dim)")

    def _load_hf(self, config: Config) -> None:
        print(f"[embed] loading HuggingFace backbone: {config.subcell_hf_model}")
        self.processor = AutoImageProcessor.from_pretrained(
            config.subcell_hf_model, cache_dir=config.cache_dir)
        self.model = ViTMAEModel.from_pretrained(
            config.subcell_hf_model, cache_dir=config.cache_dir).to(self.device).eval()
        self.model.config.mask_ratio = 0.0
        self.pool = None
        self.n_channels = 3

    @torch.no_grad()
    def embed_batch(self, batch: list) -> np.ndarray:
        if self.n_channels == 2:
            x = torch.stack(batch).to(self.device)
            outputs = self.model(pixel_values=x, mask_ratio=0.0)
            emb, _ = self.pool(outputs.last_hidden_state)
        else:
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        return emb.cpu().float().numpy()


def _norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-8)


def _resize(a: np.ndarray, size: int) -> np.ndarray:
    return np.array(
        Image.fromarray((a * 255).astype(np.uint8), mode="L").resize(
            (size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def _compose_2channel(crop_path: str, size: int) -> torch.Tensor | None:
    """Load a 2-page crop [dapi, protein] -> [2, size, size] float32 in [0,1]."""
    try:
        arr = tifffile.imread(str(crop_path))      # [2, H, W]
        if arr.ndim == 2:                          # single page fallback
            arr = np.stack([arr, arr], axis=0)
        dapi, prot = _norm(arr[0]), _norm(arr[1])
        return torch.from_numpy(np.stack([_resize(dapi, size), _resize(prot, size)], axis=0))
    except Exception as exc:                       # noqa: BLE001
        print(f"  [embed] skip {crop_path}: {exc}")
        return None


def _compose_rgb(crop_path: str, size: int) -> Image.Image | None:
    try:
        arr = tifffile.imread(str(crop_path))
        if arr.ndim == 2:
            arr = np.stack([arr, arr], axis=0)
        dapi, prot = _norm(arr[0]), _norm(arr[1])
        r = (_resize(prot, size) * 255).astype(np.uint8)
        g = (_resize(dapi, size) * 255).astype(np.uint8)
        return Image.fromarray(np.stack([r, g, r], axis=-1), mode="RGB")
    except Exception as exc:                       # noqa: BLE001
        print(f"  [embed] skip {crop_path}: {exc}")
        return None


def embed_crops(crop_index: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Embed every crop in ``crop_index`` (cell_id | channel | crop_path)."""
    out_path = config.out(EMB_FILE)
    if out_path.exists():
        print(f"[embed] {out_path} exists — loading cached embeddings.")
        return pd.read_parquet(out_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SubCellEmbedder(config, device=device)

    records: list[dict] = []
    batch_imgs: list = []
    batch_meta: list[tuple[str, str, str]] = []

    def flush() -> None:
        if not batch_imgs:
            return
        embs = embedder.embed_batch(batch_imgs)
        for (cid, ch, path), emb in zip(batch_meta, embs):
            row = {"cell_id": cid, "channel": ch, "crop_path": path}
            row.update({f"emb_{i}": float(v) for i, v in enumerate(emb)})
            records.append(row)
        batch_imgs.clear()
        batch_meta.clear()

    for r in tqdm(crop_index.itertuples(index=False), total=len(crop_index), desc="[embed]"):
        if embedder.n_channels == 2:
            img = _compose_2channel(r.crop_path, config.image_size)
        else:
            img = _compose_rgb(r.crop_path, config.image_size)
        if img is None:
            continue
        batch_imgs.append(img)
        batch_meta.append((r.cell_id, r.channel, r.crop_path))
        if len(batch_imgs) >= config.embed_batch_size:
            flush()
    flush()

    emb_df = pd.DataFrame(records)
    emb_df.to_parquet(out_path, index=False)
    print(f"[embed] saved {len(emb_df)} embeddings -> {out_path}")
    return emb_df
