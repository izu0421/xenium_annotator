"""
CLIP-style QLoRA Finetuning for Qwen2.5-VL on Xenium Signal/Noise Classification

Mirrors finetune_gemma4_qlora.py but targets Qwen/Qwen2.5-VL-7B-Instruct.

Key differences from the Gemma4 script:
  - Uses Qwen2_5_VLForConditionalGeneration (explicit class required for the VL
    forward API: pixel_values + image_grid_thw).
  - No thinking-mode prefix (<|think|> is Gemma4-specific).
  - Flash Attention 2 is fully supported on Qwen2.5-VL for Ampere+ GPUs
    (no head_dim constraint), so no model_type block-list is needed.
  - Qwen's processor emits both 'pixel_values' and 'image_grid_thw'; the
    collator stacks both tensors and the trainer forward passes both.
"""

import os
import sys
import json
import re
import logging
import importlib.util
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from PIL import Image

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

@dataclass
class FinetuneConfig:
    """Configuration for Qwen2.5-VL QLoRA finetuning."""

    # Model
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    # cache_dir: str = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/huggingface"
    cache_dir: str = "/home/yzy21/yy/huggingface"

    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"   # bfloat16 on Ampere; fp16 on older
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # Attention
    use_flash_attention: bool = True
    attn_implementation: str = "flash_attention_2"

    # LoRA
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Training mode
    enable_blind: bool = False   # True → separate text-only forward for blind branch

    # Dataset
    dataset_root: str = "dt_out/dl_dataset"
    master_sheet_file: str = "master_sheet.csv"
    test_size: float = 0.15
    val_size: float = 0.15
    max_samples: Optional[int] = None

    # Training hyperparameters
    output_dir: str = "qwen_qlora_checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1   # 7B + 29 images → tight on 80 GB
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 50
    save_total_limit: int = 3

    # CLIP-style contrastive loss
    temperature: float = 0.07
    contrastive_weight: float = 0.7

    # Data
    image_size: Tuple[int, int] = (512, 512)
    include_expression_context: bool = True
    channels_per_cell: int = 29
    include_dapi_channel: bool = False

    # Misc
    seed: int = 42
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class XeniumSignalNoiseDataset(Dataset):
    """Per-cell multi-channel panel dataset for Xenium signal/noise classification."""

    def __init__(
        self,
        master_sheet_path: Path,
        dataset_root: Path,
        processor,
        tokenizer,
        config: FinetuneConfig,
        split: str = "train",
    ):
        self.dataset_root = dataset_root
        self.processor = processor
        self.tokenizer = tokenizer
        self.config = config
        self.split = split

        self.df = pd.read_csv(master_sheet_path)

        all_image_cols = [c for c in self.df.columns if c.endswith("_image")]
        if not config.include_dapi_channel:
            all_image_cols = [c for c in all_image_cols if c.lower() != "dapi_image"]

        self.image_cols = all_image_cols[: config.channels_per_cell]

        if not self.image_cols:
            raise ValueError("No protein image columns found in master sheet")
        if len(self.image_cols) < config.channels_per_cell:
            raise ValueError(
                f"Expected at least {config.channels_per_cell} channels, "
                f"found {len(self.image_cols)}"
            )

        logger.info(f"Using {len(self.image_cols)} channels per cell")

        self.pairs = []
        valid_rows = self.df.dropna(subset=self.image_cols, how="any")
        if config.max_samples and len(valid_rows) > config.max_samples:
            valid_rows = valid_rows.sample(n=config.max_samples, random_state=config.seed)

        for idx, row in valid_rows.iterrows():
            image_paths = [self._resolve_path(row[col]) for col in self.image_cols]
            if not all(p.exists() for p in image_paths):
                missing = [str(p) for p in image_paths if not p.exists()]
                logger.warning(f"Skipping cell; missing images: {missing[:3]}")
                continue

            channel_names = [self._marker_from_column(c) for c in self.image_cols]

            expr_context = ""
            if config.include_expression_context and "genes" in self.df.columns:
                raw = row.get("genes", "")
                expr_context = str(raw).strip() if pd.notna(raw) else ""

            self.pairs.append({
                "image_paths": image_paths,
                "channel_names": channel_names,
                "cell_id": row.get("cell_id", f"cell_{idx}"),
                "genes": expr_context,
            })

        logger.info(f"Total samples: {len(self.pairs)}")

        if split in ("train", "val", "test"):
            self._split_dataset()

    # ------------------------------------------------------------------
    def _split_dataset(self):
        total = len(self.pairs)
        test_n = int(total * self.config.test_size)
        val_n  = int((total - test_n) * self.config.val_size)
        train_n = total - test_n - val_n

        rng = np.random.RandomState(self.config.seed)
        indices = rng.permutation(total)
        split_map = {
            "train": indices[:train_n],
            "val":   indices[train_n: train_n + val_n],
            "test":  indices[train_n + val_n:],
        }
        self.pairs = [self.pairs[i] for i in split_map[self.split]]
        logger.info(f"{self.split.upper()} set: {len(self.pairs)} samples")

    def _resolve_path(self, img_path: str) -> Path:
        p = Path(str(img_path))
        return p if p.is_absolute() else (self.dataset_root / p).resolve()

    def _marker_from_column(self, col_name: str) -> str:
        marker = re.sub(r"^protein_", "", col_name)
        marker = re.sub(r"_image$", "", marker)
        return marker.replace("_", "/").upper()

    # ------------------------------------------------------------------
    def _build_messages(self, channel_names: List[str], images: List[Image.Image],
                        genes: str, include_image: bool) -> List[dict]:
        system_msg = (
            "You are an expert computational pathologist reviewing 10x Xenium "
            "spatial proteomics. Follow every instruction precisely and return "
            "only the requested JSON."
        )

        expr_block = ""
        if genes and self.config.include_expression_context:
            expr_block = (
                f"\n=== GENE EXPRESSION ===\n{genes}\n=== END EXPRESSION ===\n"
            )

        channel_block = ", ".join(channel_names)
        n = len(channel_names)

        if include_image:
            user_content: list = []
            for i, (name, img) in enumerate(zip(channel_names, images), start=1):
                user_content.append({"type": "text", "text": f"Image {i} stain/channel: {name}"})
                user_content.append({"type": "image", "image": img})
            user_content.append({"type": "text", "text": (
                f"Analyze this {n}-channel immunofluorescence panel from 10x Xenium spatial proteomics.\n"
                f"Channels: {channel_block}\n"
                f"{expr_block}\n"
                "Classify the signal:\n"
                "1. Examine morphology and intensity across channels.\n"
                "2. Use gene expression as supporting context (not strict gating).\n"
                '3. Return JSON: {"call": "SIGNAL" or "NOISE", "confidence": 0.0-1.0, '
                '"reasoning": "brief explanation", "marker_context": "panel summary"}'
            )})
        else:
            user_content = (
                f"Based on gene expression context for this {n}-channel panel (no image provided):\n"
                f"Channels: {channel_block}\n"
                f"{expr_block}\n"
                "Classify likely signal.\n"
                'Return JSON: {"call": "SIGNAL" or "NOISE", "confidence": 0.0-1.0, '
                '"reasoning": "brief explanation", "marker_context": "panel summary"}'
            )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_content},
        ]

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict:
        pair = self.pairs[idx]

        images: List[Image.Image] = []
        for p in pair["image_paths"]:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception as exc:
                logger.error(f"Failed to load {p}: {exc}")
                images.append(Image.new("RGB", self.config.image_size))

        channel_names = pair["channel_names"]
        genes = pair["genes"]
        
        # DEBUG: log on first sample
        if idx == 0 and not hasattr(self, "_logged_dataset"):
            logger.info(f"[DEBUG] Dataset: loading {len(images)} images per sample")
            logger.info(f"[DEBUG] Dataset: channel names = {channel_names}")
            self._logged_dataset = True

        # ── Grounded inputs (image + text) ────────────────────────────────
        msgs_grounded = self._build_messages(channel_names, images, genes, include_image=True)
        chat_grounded = self.processor.apply_chat_template(
            msgs_grounded, tokenize=False, add_generation_prompt=True
        )
        enc_grounded = self.processor(
            text=[chat_grounded],
            images=images,
            padding=True,
            return_tensors="pt",
        )

        # ── Blind inputs (text only) ───────────────────────────────────────
        if self.config.enable_blind:
            msgs_blind = self._build_messages(channel_names, images, genes, include_image=False)
            chat_blind = self.processor.apply_chat_template(
                msgs_blind, tokenize=False, add_generation_prompt=True
            )
            # No images= argument → no image tokens in the sequence
            enc_blind = self.processor(
                text=[chat_blind],
                padding=True,
                return_tensors="pt",
            )
        else:
            # Reuse grounded token ids; compute_loss detects equality and skips
            # the blind forward to avoid crashing on image-placeholder tokens
            # without pixel_values. 
            enc_blind = {
                "input_ids":      enc_grounded["input_ids"],
                "attention_mask": enc_grounded["attention_mask"],
            }

        # Qwen2.5-VL emits pixel_values + image_grid_thw; extract both.
        pv  = enc_grounded.get("pixel_values", None)
        thw = enc_grounded.get("image_grid_thw", None)

        return {
            "input_ids_grounded":      enc_grounded["input_ids"].squeeze(0),
            "attention_mask_grounded": enc_grounded["attention_mask"].squeeze(0),
            "pixel_values_grounded":   pv.squeeze(0) if pv is not None else None,
            "image_grid_thw_grounded": thw.squeeze(0) if thw is not None else None,
            "input_ids_blind":         enc_blind["input_ids"].squeeze(0),
            "attention_mask_blind":    enc_blind["attention_mask"].squeeze(0),
            "channel_names":           "|".join(channel_names),
            "cell_id":                 pair["cell_id"],
        }


# ---------------------------------------------------------------------------
# Contrastive loss
# ---------------------------------------------------------------------------

class CLIPContrastiveLoss(nn.Module):
    """CLIP-style contrastive loss (image features vs. grounded / blind text)."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        # Use a tensor rather than nn.Parameter, because this module is not
        # injected into the Trainer's optimizer (which only sees model.parameters()).
        self.register_buffer("logit_scale", torch.tensor(np.log(1 / temperature)))

    def forward(self, image_features, text_features_grounded, text_features_blind):
        B = image_features.shape[0]

        img  = F.normalize(image_features,        dim=-1)
        tg   = F.normalize(text_features_grounded, dim=-1)
        tb   = F.normalize(text_features_blind,    dim=-1)

        scale = self.logit_scale.exp()
        labels = torch.arange(B, device=img.device)

        loss_ig  = F.cross_entropy(scale * img @ tg.t(),  labels)   # image ↔ grounded
        loss_ib  = F.cross_entropy(scale * img @ tb.t(),  labels)   # image ↔ blind (reg)
        loss_ii  = F.cross_entropy(scale * img @ img.t(), labels)   # image ↔ image (sep)

        return 0.7 * loss_ig + 0.2 * loss_ib + 0.1 * loss_ii


# ---------------------------------------------------------------------------
# Custom Trainer
# ---------------------------------------------------------------------------

class CLIPQLoRATrainer(Trainer):
    """HuggingFace Trainer with CLIP-style contrastive loss."""

    def __init__(self, *args, contrastive_loss_fn=None, contrastive_weight=0.7, **kwargs):
        super().__init__(*args, **kwargs)
        self.contrastive_loss_fn = contrastive_loss_fn
        self.contrastive_weight  = contrastive_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Strip non-tensor metadata injected by the collator
        inputs.pop("channel_names", None)
        inputs.pop("cell_id", None)

        input_ids_grounded      = inputs["input_ids_grounded"]
        attention_mask_grounded = inputs["attention_mask_grounded"]
        input_ids_blind         = inputs["input_ids_blind"]
        attention_mask_blind    = inputs["attention_mask_blind"]
        pixel_values            = inputs.get("pixel_values_grounded")
        image_grid_thw          = inputs.get("image_grid_thw_grounded")

        # DEBUG: log tensor shapes on first step to verify all images are present
        if not hasattr(self, "_logged_shapes"):
            logger.info(f"[DEBUG] pixel_values shape: {pixel_values.shape if pixel_values is not None else None}")
            logger.info(f"[DEBUG] image_grid_thw shape: {image_grid_thw.shape if image_grid_thw is not None else None}")
            if pixel_values is not None:
                logger.info(f"[DEBUG] pixel_values dtype: {pixel_values.dtype}, device: {pixel_values.device}")
            self._logged_shapes = True

        # Build kwargs for the VL forward; image_grid_thw is required when
        # pixel_values is present (Qwen2.5-VL internal packing).
        vl_kwargs: dict = {}
        if pixel_values is not None:
            pv = pixel_values.to(torch.bfloat16)
            pv.requires_grad_(True)
            vl_kwargs["pixel_values"] = pv
        if image_grid_thw is not None:
            vl_kwargs["image_grid_thw"] = image_grid_thw

        # ── Diagnose image token / feature count mismatch ─────────────────
        if not hasattr(self, "_logged_token_counts"):
            base_cfg = getattr(model, "config", None)
            img_tok_id = getattr(base_cfg, "image_token_id", None)
            if img_tok_id is not None and image_grid_thw is not None:
                n_tok = (input_ids_grounded == img_tok_id).sum().item()
                thw = image_grid_thw
                n_patches = pixel_values.shape[0] if pixel_values is not None else 0
                n_merged  = (thw[:, 0] * (thw[:, 1] // 2) * (thw[:, 2] // 2)).sum().item()
                n_unmerged = thw[:, 0].mul(thw[:, 1]).mul(thw[:, 2]).sum().item()
                logger.info(f"[DIAG] image_token_id={img_tok_id}")
                logger.info(f"[DIAG] n_image_tokens_in_ids={n_tok}")
                logger.info(f"[DIAG] n_patches_in_pixel_values={n_patches}")
                logger.info(f"[DIAG] sum(T*H*W) unmerged={n_unmerged:.0f}")
                logger.info(f"[DIAG] sum(T*(H//2)*(W//2)) merged={n_merged:.0f}")
                logger.info(f"[DIAG] grid_thw[:3]={thw[:3].tolist()}")
            self._logged_token_counts = True

        # ── Grounded forward ──────────────────────────────────────────────
        out_grounded = model(
            input_ids=input_ids_grounded,
            attention_mask=attention_mask_grounded,
            output_hidden_states=True,
            return_dict=True,
            **vl_kwargs,
        )

        hs = out_grounded.hidden_states[-1]                          # [B, T, D]
        w  = attention_mask_grounded.unsqueeze(-1).to(hs.dtype)      # [B, T, 1]
        # Mean-pool over tokens weighted by attention mask → image features
        image_features        = (hs * w).sum(1) / w.sum(1).clamp(min=1)
        text_features_grounded = hs[:, -1, :]                       # last-token

        # CLIP-style contrastive loss needs at least 2 samples in a micro-batch.
        # With B=1, cross-entropy over a [1,1] logit matrix is exactly zero and
        # gradients vanish, causing silent no-op training.
        if image_features.shape[0] < 2 and "labels" not in inputs:
            raise ValueError(
                "Contrastive training requires per-step batch size >= 2. "
                "Current micro-batch is 1, which yields zero loss/zero gradients. "
                "Increase per_device_train_batch_size to at least 2, or provide labels "
                "for generation-loss training."
            )

        # ── Blind forward (or reuse grounded) ────────────────────────────
        if torch.equal(input_ids_blind, input_ids_grounded):
            # enable_blind=False: reuse grounded hidden states to avoid
            # a second forward with image-placeholder tokens but no pixel_values
            text_features_blind = text_features_grounded.detach()
        else:
            out_blind = model(
                input_ids=input_ids_blind,
                attention_mask=attention_mask_blind,
                output_hidden_states=True,
                return_dict=True,
            )
            text_features_blind = out_blind.hidden_states[-1][:, -1, :]

        # ── Contrastive loss ──────────────────────────────────────────────
        if self.contrastive_loss_fn is not None:
            contrastive_loss = self.contrastive_loss_fn(
                image_features, text_features_grounded, text_features_blind
            )
        else:
            contrastive_loss = torch.tensor(0.0, device=input_ids_grounded.device)

        # ── Generation loss (only when labelled data is available) ────────
        if "labels" in inputs:
            out_gen = model(
                input_ids=input_ids_grounded,
                attention_mask=attention_mask_grounded,
                labels=inputs["labels"],
                return_dict=True,
                **vl_kwargs,
            )
            generation_loss = out_gen.loss
        else:
            generation_loss = torch.tensor(0.0, device=input_ids_grounded.device)

        loss = (
            (1 - self.contrastive_weight) * generation_loss
            + self.contrastive_weight * contrastive_loss
        )

        if return_outputs:
            return loss, type("Output", (), {"loss": loss})()
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Remap grounded-suffixed keys to the names Qwen2.5-VL forward() expects,
        then delegate to the default prediction_step implementation."""
        inputs = self._prepare_inputs(inputs)
        inputs.pop("channel_names", None)
        inputs.pop("cell_id", None)

        remapped = {
            "input_ids":      inputs.get("input_ids_grounded"),
            "attention_mask": inputs.get("attention_mask_grounded"),
        }
        if inputs.get("pixel_values_grounded") is not None:
            remapped["pixel_values"]   = inputs["pixel_values_grounded"]
        if inputs.get("image_grid_thw_grounded") is not None:
            remapped["image_grid_thw"] = inputs["image_grid_thw_grounded"]

        return super().prediction_step(model, remapped, prediction_loss_only, ignore_keys=ignore_keys)


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

def xenium_data_collator(batch: List[Dict]) -> Dict:
    """Custom collator for Xenium samples.

    Handles:
      - String metadata fields (channel_names, cell_id)
      - Optional pixel_values / image_grid_thw (Qwen2.5-VL specific)
      - Variable-length token sequences (right-pad to batch max)
    """
    channel_names_list = [item.pop("channel_names") for item in batch]
    cell_id_list       = [item.pop("cell_id")        for item in batch]

    pixel_values_list  = [item.pop("pixel_values_grounded")   for item in batch]
    thw_list           = [item.pop("image_grid_thw_grounded")  for item in batch]

    has_pixels = all(pv  is not None for pv  in pixel_values_list)
    has_thw    = all(thw is not None for thw in thw_list)

    # Right-pad variable-length 1-D token sequences
    pad_specs = {
        "input_ids_grounded":      0,
        "attention_mask_grounded": 0,
        "input_ids_blind":         0,
        "attention_mask_blind":    0,
    }
    collated: Dict = {}
    for key, pad_val in pad_specs.items():
        tensors = [item[key] for item in batch]
        max_len = max(t.shape[0] for t in tensors)
        collated[key] = torch.stack(
            [F.pad(t, (0, max_len - t.shape[0]), value=pad_val) for t in tensors]
        )

    # Qwen2.5-VL expects vision inputs batched by concatenation over images,
    # not by adding a batch dimension.
    if has_pixels:
        try:
            collated["pixel_values_grounded"] = torch.cat(pixel_values_list, dim=0)
            # DEBUG: log how many images per batch
            # logger.info(f"[DEBUG] Collator: concatenated pixel_values shape = {collated['pixel_values_grounded'].shape}")
        except RuntimeError:
            # Mismatched shapes → cannot concat; pass None and let the model skip vision.
            logger.warning(
                "pixel_values shapes differ across batch items; "
                "skipping pixel_values for this batch."
            )
            collated["pixel_values_grounded"] = None
    else:
        collated["pixel_values_grounded"] = None

    if has_thw:
        try:
            norm_thw = [t.unsqueeze(0) if t.ndim == 1 else t for t in thw_list]
            collated["image_grid_thw_grounded"] = torch.cat(norm_thw, dim=0)
        except RuntimeError:
            logger.warning(
                "image_grid_thw shapes differ across batch items; "
                "skipping image_grid_thw for this batch."
            )
            collated["image_grid_thw_grounded"] = None
    else:
        collated["image_grid_thw_grounded"] = None

    collated["channel_names"] = channel_names_list
    collated["cell_id"]       = cell_id_list
    return collated


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def setup_model_and_processor(config: FinetuneConfig):
    """Load Qwen2.5-VL with 4-bit quantization and QLoRA adapters."""

    logger.info(f"Loading model: {config.model_id}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )

    processor = AutoProcessor.from_pretrained(config.model_id, cache_dir=config.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, cache_dir=config.cache_dir)

    # Flash Attention 2 is fully compatible with Qwen2.5-VL on Ampere+ (CC >= 8).
    # No model_type block-list needed (unlike Gemma4).
    attn_impl = "sdpa"
    if config.use_flash_attention:
        flash_attn_available = importlib.util.find_spec("flash_attn") is not None
        if flash_attn_available and torch.cuda.is_available():
            if torch.cuda.get_device_capability()[0] >= 8:
                attn_impl = config.attn_implementation
                logger.info(f"Using attention implementation: {attn_impl}")
            else:
                logger.warning(
                    f"GPU CC < 8; FlashAttention2 not supported. Falling back to sdpa."
                )
        else:
            logger.warning("flash_attn or CUDA unavailable. Falling back to sdpa.")
    else:
        logger.info("Flash attention disabled; using sdpa.")

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            quantization_config=bnb_config,
            device_map={"":0},
            torch_dtype=torch.bfloat16,
            cache_dir=config.cache_dir,
            attn_implementation=attn_impl,
        )
    except Exception as exc:
        if attn_impl != "sdpa":
            logger.warning(f"Model load failed with {attn_impl} ({exc}). Retrying with sdpa.")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.model_id,
                quantization_config=bnb_config,
                device_map={"":0},
                torch_dtype=torch.bfloat16,
                cache_dir=config.cache_dir,
                attn_implementation="sdpa",
            )
        else:
            raise

    # KV-cache is incompatible with gradient checkpointing
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    # prepare_model_for_kbit_training upcasts non-quantized layers to fp32.
    # The vision encoder must be bf16 for flash_attn_varlen_func to work.
    # DO NOT generically downcast all Linear layers (e.g. lm_head) or you'll get 
    # dtype mismatches (BFloat16 != float) in the forward pass.
    if hasattr(model, "visual"):
        model.visual.to(torch.bfloat16)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        task_type=config.lora_task_type,
        target_modules=config.lora_target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, processor, tokenizer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config: Optional[FinetuneConfig] = None):
    if config is None:
        config = FinetuneConfig()

    logger.info("=" * 80)
    logger.info("CLIP-style QLoRA Finetuning for Qwen2.5-VL")
    logger.info("=" * 80)
    logger.info(f"Config: {config}")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model, processor, tokenizer = setup_model_and_processor(config)

    dataset_root = Path(config.dataset_root).resolve()
    master_sheet_path = dataset_root / config.master_sheet_file
    if not master_sheet_path.exists():
        raise FileNotFoundError(f"Master sheet not found: {master_sheet_path}")

    logger.info(f"Loading datasets from: {dataset_root}")
    train_dataset = XeniumSignalNoiseDataset(
        master_sheet_path, dataset_root, processor, tokenizer, config, split="train"
    )
    val_dataset = XeniumSignalNoiseDataset(
        master_sheet_path, dataset_root, processor, tokenizer, config, split="val"
    )
    test_dataset = XeniumSignalNoiseDataset(
        master_sheet_path, dataset_root, processor, tokenizer, config, split="test"
    )
    logger.info(f"Train: {len(train_dataset)}  Val: {len(val_dataset)}  Test: {len(test_dataset)}")

    is_ampere = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        report_to=config.report_to,
        logging_first_step=True,
        remove_unused_columns=False,
        seed=config.seed,
        dataloader_drop_last=True,
        optim="paged_adamw_8bit",
        bf16=is_ampere,
        fp16=(torch.cuda.is_available() and not is_ampere),
    )

    _model_device = next(model.parameters()).device
    contrastive_loss_fn = CLIPContrastiveLoss(temperature=config.temperature).to(_model_device)

    trainer = CLIPQLoRATrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=xenium_data_collator,
        contrastive_loss_fn=contrastive_loss_fn,
        contrastive_weight=config.contrastive_weight,
    )

    logger.info("Starting training...")
    trainer.train()

    final_dir = Path(config.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info(f"Final model saved to: {final_dir}")

    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    logger.info(f"Test results: {test_results}")

    with open(Path(config.output_dir) / "test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)

    logger.info("=" * 80)
    logger.info("Training complete!")
    logger.info("=" * 80)


if __name__ == "__main__":
    config = FinetuneConfig()
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            cfg_dict = json.load(f)
        for k, v in cfg_dict.items():
            if hasattr(config, k):
                setattr(config, k, v)
    main(config)
