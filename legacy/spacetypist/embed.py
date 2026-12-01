"""Step 1 – Embed every (cell, channel) image with a SubCell ViT-MAE encoder.

SubCell (CellProfiling/subcell-embed) is a ViT-B/16 trained on 2-channel HPA images
(DNA/DAPI + Protein).  Public weights: s3://czi-subcell-public/models/
    DNA-Protein_MAE-CellS-ProtS-Pool.pth

When config.subcell_checkpoint points to that .pth file:
  • Input: 2-channel [dapi, protein] tensors, 448×448, min-max normalised to [0,1]
  • Pooling: GatedAttentionPooler (2 heads) → 1536-dim embeddings

Fallback (no checkpoint set):
  • Uses facebook/vit-mae-base with 3-channel RGB images, 224×224
  • Mean-pool patch tokens → 768-dim embeddings

Output: <out_dir>/embeddings.parquet
    cell_id | channel | image_path | emb_0 … emb_D
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    """Remap SubCell checkpoint keys to current HuggingFace ViTMAEModel naming."""
    out = {}
    for k, v in raw_sd.items():
        for pat, rep in _SUBCELL_KEY_REMAP:
            new, n = re.subn(pat, rep, k)
            if n:
                out[new] = v
                break
    return out

# ─── Gated Attention Pooler ──────────────────────────────────────────────────

class GatedAttentionPooler(nn.Module):
    """Replicates SubCell's GatedAttentionPooler from attention_pooling.py.

    Architecture matches the saved weights in the public .pth checkpoint:
        attention_v = Sequential(Dropout, Linear(dim→int_dim), Tanh)
        attention_u = Sequential(Dropout, Linear(dim→int_dim), GELU)
        attention    = Linear(int_dim, num_heads)
    Output shape: [N, num_heads * dim] = [N, 1536] for num_heads=2, dim=768.
    """

    def __init__(self, dim: int = 768, int_dim: int = 512, num_heads: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.attention_v = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim, int_dim), nn.Tanh()
        )
        self.attention_u = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim, int_dim), nn.GELU()
        )
        self.attention = nn.Linear(int_dim, num_heads)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [N, L, dim] — full sequence including CLS at index 0
        v = self.attention_v(x)               # [N, L, int_dim]
        u = self.attention_u(x)               # [N, L, int_dim]
        attn = self.attention(v * u)          # [N, L, num_heads]
        attn = self.softmax(attn.permute(0, 2, 1))  # [N, num_heads, L]
        out = torch.bmm(attn, x)             # [N, num_heads, dim]
        return out.reshape(out.shape[0], -1), attn  # [N, num_heads*dim]


# ─── Backbone ────────────────────────────────────────────────────────────────

class SubCellEmbedder:
    """ViT-MAE encoder with GatedAttentionPooler, loaded from SubCell .pth checkpoint.

    When config.subcell_checkpoint is set:
      - 2-channel input [dapi, protein], 448×448, min-max [0,1]
      - GatedAttentionPooler → 1536-dim output
    Fallback (no checkpoint):
      - HuggingFace facebook/vit-mae-base, 3-channel RGB, 224×224
      - Mean-pool patch tokens → 768-dim output
    """

    def __init__(self, config: Config, device: str = "cuda"):
        self.device = device
        self.image_size = config.image_size

        if config.subcell_checkpoint:
            self._load_subcell(config)
        else:
            self._load_hf(config)

    def _load_subcell(self, config: Config) -> None:
        """Load SubCell 2-channel MAE encoder + GatedAttentionPooler from .pth file."""
        from pathlib import Path
        ckpt_path = Path(config.subcell_checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"SubCell checkpoint not found: {ckpt_path}")

        print(f"[embed] loading SubCell checkpoint: {ckpt_path.name}")
        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        # Build encoder: ViT-B/16, 2-channel, 448×448
        vit_cfg = ViTMAEConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            image_size=config.image_size,   # 448
            patch_size=16,
            num_channels=2,
            mask_ratio=0.0,
        )
        self.model = ViTMAEModel(vit_cfg).to(self.device).eval()
        enc_sd = _remap_subcell_enc(raw_sd)
        self.model.load_state_dict(enc_sd, strict=True)

        # Build pool model
        self.pool = GatedAttentionPooler(dim=768, int_dim=512, num_heads=2).to(self.device).eval()
        pool_sd = {k.removeprefix("pool_model."): v
                   for k, v in raw_sd.items() if k.startswith("pool_model.")}
        self.pool.load_state_dict(pool_sd, strict=True)

        self.processor = None   # not used in 2-channel mode
        self.n_channels = 2
        print(f"[embed] SubCell encoder loaded (2-ch, {config.image_size}px, 1536-dim)")

    def _load_hf(self, config: Config) -> None:
        """Fallback: HuggingFace facebook/vit-mae-base (3-channel RGB)."""
        print(f"[embed] loading HuggingFace backbone: {config.subcell_hf_model}")
        self.processor = AutoImageProcessor.from_pretrained(
            config.subcell_hf_model, cache_dir=config.cache_dir
        )
        self.model = ViTMAEModel.from_pretrained(
            config.subcell_hf_model, cache_dir=config.cache_dir
        ).to(self.device).eval()
        self.model.config.mask_ratio = 0.0
        self.pool = None
        self.n_channels = 3

    @torch.no_grad()
    def embed_batch(self, batch: list) -> np.ndarray:
        """Return (N, D) float32 embeddings.

        batch is a list of PIL Images (3-ch mode) or [2, H, W] float tensors (2-ch mode).
        """
        if self.n_channels == 2:
            # Stack pre-built tensors: list of [2,H,W] → [N,2,H,W]
            x = torch.stack(batch).to(self.device)
            outputs = self.model(pixel_values=x, mask_ratio=0.0)
            emb, _ = self.pool(outputs.last_hidden_state)
        else:
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        return emb.cpu().float().numpy()


# ─── Image loading ───────────────────────────────────────────────────────────

def _load_u8(path: Path) -> np.ndarray:
    """Load a uint16 TIF grayscale image and return a uint8 2-D array."""
    arr = tifffile.imread(str(path))
    if arr.ndim == 3:
        # Some TIFs are (C, H, W) or (H, W, C); collapse to 2-D
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo + 1e-8)
    return (arr * 255).astype(np.uint8)

def _load_f32(path: Path) -> np.ndarray:
    """Load a uint16 TIF and return a float32 2-D array normalised to [0, 1]."""
    arr = tifffile.imread(str(path))
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


def _compose_2channel(
    protein_path: Path,
    dapi_path: Path | None,
    size: int,
) -> torch.Tensor | None:
    """
    Build a [2, size, size] float32 tensor [dapi, protein] in [0, 1].
    Used with the SubCell 2-channel checkpoint.
    """
    try:
        prot = _load_f32(protein_path)
        dapi = _load_f32(dapi_path) if (dapi_path and dapi_path.exists()) else prot.copy()

        def resize(a: np.ndarray) -> np.ndarray:
            return np.array(
                Image.fromarray((a * 255).astype(np.uint8), mode="L").resize(
                    (size, size), Image.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0

        return torch.from_numpy(np.stack([resize(dapi), resize(prot)], axis=0))  # [2,H,W]
    except Exception as exc:
        print(f"  [embed] skip {protein_path.name}: {exc}")
        return None

def _compose_rgb(
    protein_path: Path,
    dapi_path: Path | None,
    size: int,
) -> Image.Image | None:
    """
    Build a 3-channel PIL Image [protein, dapi, protein] at (size × size).
    Used with the HuggingFace fallback backbone.
    Falls back to [protein, protein, protein] if DAPI is unavailable.
    """
    try:
        prot = _load_u8(protein_path)
        dapi = _load_u8(dapi_path) if (dapi_path and dapi_path.exists()) else prot.copy()

        def resize(a: np.ndarray) -> np.ndarray:
            return np.array(
                Image.fromarray(a, mode="L").resize((size, size), Image.BILINEAR)
            )

        r = resize(prot)
        g = resize(dapi)
        b = resize(prot)
        return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    except Exception as exc:
        print(f"  [embed] skip {protein_path.name}: {exc}")
        return None


# ─── Main entry point ────────────────────────────────────────────────────────

def embed_dataset(config: Config) -> pd.DataFrame:
    """
    Embed all (cell, channel) pairs listed in master_sheet.
    Saves to <out_dir>/embeddings.parquet and returns the DataFrame.
    If the file already exists, loads and returns it without re-computing.
    """
    out_path = config.out(EMB_FILE)
    if out_path.exists():
        print(f"[embed] {out_path} exists — loading cached embeddings.")
        return pd.read_parquet(out_path)

    config.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.master_sheet)

    img_cols = [c for c in df.columns if c.endswith("_image") and c != "dapi_image"]
    if config.channels:
        img_cols = [
            c for c in img_cols
            if any(ch.lower() in c.lower() for ch in config.channels)
        ]

    if config.max_cells > 0:
        df = df.head(config.max_cells)

    n_total = len(df) * len(img_cols)
    print(f"[embed] {len(df)} cells × {len(img_cols)} channels = {n_total} images")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SubCellEmbedder(config, device=device)

    records: list[dict] = []
    batch_imgs: list[Image.Image] = []
    batch_meta: list[tuple[str, str, str]] = []   # (cell_id, channel, image_path)

    def flush() -> None:
        if not batch_imgs:
            return
        embs = embedder.embed_batch(batch_imgs)
        for (cell_id, channel, img_path), emb in zip(batch_meta, embs):
            row: dict = {"cell_id": cell_id, "channel": channel, "image_path": img_path}
            row.update({f"emb_{i}": float(v) for i, v in enumerate(emb)})
            records.append(row)
        batch_imgs.clear()
        batch_meta.clear()

    def resolve(raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else Path(config.dataset_root) / p

    with tqdm(total=n_total, desc="[embed]", unit="img") as pbar:
        for _, row in df.iterrows():
            dapi_raw = row.get("dapi_image", "")
            dapi_path: Path | None = (
                resolve(str(dapi_raw))
                if dapi_raw and not pd.isna(dapi_raw)
                else None
            )
            for col in img_cols:
                raw = row.get(col)
                if not raw or pd.isna(raw):
                    pbar.update(1)
                    continue
                prot_path = resolve(str(raw))
                channel = col.removeprefix("protein_").removesuffix("_image").upper()

                if embedder.n_channels == 2:
                    img = _compose_2channel(prot_path, dapi_path, config.image_size)
                else:
                    img = _compose_rgb(prot_path, dapi_path, config.image_size)
                if img is not None:
                    batch_imgs.append(img)
                    batch_meta.append((row["cell_id"], channel, str(prot_path)))

                if len(batch_imgs) >= config.embed_batch_size:
                    flush()
                pbar.update(1)

    flush()

    emb_df = pd.DataFrame(records)
    emb_df.to_parquet(out_path, index=False)
    print(f"[embed] saved {len(emb_df)} embeddings → {out_path}")
    return emb_df
