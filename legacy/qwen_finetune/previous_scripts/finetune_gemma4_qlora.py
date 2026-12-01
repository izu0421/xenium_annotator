"""
CLIP-style QLoRA Finetuning for Gemma4 on Xenium Signal/Noise Classification

This script finetunes Gemma4 using:
1. 4-bit quantization for memory efficiency
2. QLoRA (Quantized LoRA) adapters
3. CLIP-style contrastive loss on image-text pairs
4. Xenium protein imaging dataset with signal/noise labels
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
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from PIL import Image

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.model_selection import train_test_split

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Thinking-mode ─────────────────────────────────────────────────────────────────────
# Prefix that activates structured chain-of-thought in Gemma4.
THINKING_SYSTEM_PREFIX = "<|think|>"

# Regex to strip thinking blocks from model output at training time so the
# generation loss target is computed on the clean JSON answer only.
import re as _re
_THINKING_STRIP_RE = _re.compile(r"<\|channel>thought\s*(.*?)\s*<channel\|>", _re.DOTALL)


@dataclass
class FinetuneConfig:
    """Configuration for QLoRA finetuning"""
    
    # Model & Quantization
    # model_id: str = "google/gemma-4-31B-it"
    model_id: str = "google/gemma-4-E2B-it"
    # cache_dir: str = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/huggingface"
    cache_dir: str = "/home/yzy21/yy/huggingface"
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"  # Match bf16 training on Ampere; float16 elsewhere
    bnb_4bit_quant_type: str = "nf4"  # NormalFloat4
    bnb_4bit_use_double_quant: bool = True
    use_flash_attention: bool = True
    attn_implementation: str = "flash_attention_2"
    
    # LoRA Configuration
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj.linear", "v_proj.linear", "k_proj.linear", "o_proj.linear"])

    # Thinking Mode
    enable_thinking: bool = True   # Insert <|think|> in system prompt
    enable_blind: bool = False
    
    # Dataset Configuration
    dataset_root: str = "dt_out/dl_dataset"
    dataset_type: str = "dl_dataset"  # "dl_dataset" or "dl_dataset_v2"
    master_sheet_file: str = "master_sheet.csv"
    test_size: float = 0.15
    val_size: float = 0.15
    max_samples: Optional[int] = None  # Use all if None
    
    # Training Configuration
    output_dir: str = "gemma4_qlora_checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 50
    save_total_limit: int = 3
    
    # CLIP-style Loss Configuration
    temperature: float = 0.07
    contrastive_weight: float = 0.7  # Weight for contrastive loss vs. generation loss
    
    # Data Configuration
    max_new_tokens: int = 256
    image_size: Tuple[int, int] = (512, 512)
    include_expression_context: bool = True
    channels_per_cell: int = 29
    include_dapi_channel: bool = False
    
    # Seed & Device
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Logging
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])
    log_model: bool = True


class XeniumSignalNoiseDataset(Dataset):
    """
    Dataset for Xenium signal/noise classification.
    Creates per-cell multi-channel panels with channel-labeled images.
    """
    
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
        
        # Load master sheet
        self.df = pd.read_csv(master_sheet_path)
        
        # Get image columns and build a fixed panel definition.
        all_image_cols = [c for c in self.df.columns if c.endswith("_image")]
        if not config.include_dapi_channel:
            all_image_cols = [c for c in all_image_cols if c.lower() != "dapi_image"]

        self.image_cols = all_image_cols[: config.channels_per_cell]
        
        if not self.image_cols:
            raise ValueError("No protein image columns found in master sheet")
        
        if len(self.image_cols) < config.channels_per_cell:
            raise ValueError(
                f"Expected at least {config.channels_per_cell} channel columns, found {len(self.image_cols)}"
            )

        logger.info(f"Using {len(self.image_cols)} channels per cell")
        
        # Create per-cell multi-channel samples.
        self.pairs = []
        valid_rows = self.df.dropna(subset=self.image_cols, how="any")

        if config.max_samples and len(valid_rows) > config.max_samples:
            valid_rows = valid_rows.sample(n=config.max_samples, random_state=config.seed)

        for idx, row in valid_rows.iterrows():
            image_paths = [self._resolve_path(row[col]) for col in self.image_cols]
            if not all(p.exists() for p in image_paths):
                missing = [str(p) for p in image_paths if not p.exists()]
                logger.warning(f"Skipping cell with missing channel images: {missing[:3]}")
                continue

            channel_names = [self._marker_from_column(c) for c in self.image_cols]

            expr_context = ""
            if config.include_expression_context and "genes" in self.df.columns:
                expr_ctx = row.get("genes", "")
                expr_context = str(expr_ctx).strip() if pd.notna(expr_ctx) else ""

            cell_id = row.get("cell_id", f"cell_{idx}")

            self.pairs.append({
                "image_paths": image_paths,
                "channel_names": channel_names,
                "cell_id": cell_id,
                "genes": expr_context,
                "channel_columns": list(self.image_cols),
            })

        logger.info(f"Total per-cell panel samples: {len(self.pairs)}")
        
        # Train/val/test split
        if split in ["train", "val", "test"]:
            self._split_dataset()
    
    def _split_dataset(self):
        """Split dataset into train/val/test"""
        total = len(self.pairs)
        test_size = int(total * self.config.test_size)
        val_size = int((total - test_size) * self.config.val_size)
        train_size = total - test_size - val_size
        
        indices = np.arange(total)
        np.random.seed(self.config.seed)
        np.random.shuffle(indices)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        if self.split == "train":
            self.pairs = [self.pairs[i] for i in train_indices]
        elif self.split == "val":
            self.pairs = [self.pairs[i] for i in val_indices]
        elif self.split == "test":
            self.pairs = [self.pairs[i] for i in test_indices]
        
        logger.info(f"{self.split.upper()} set size: {len(self.pairs)}")
    
    def _resolve_path(self, img_path: str) -> Path:
        """Resolve image path"""
        p = Path(str(img_path))
        return p if p.is_absolute() else (self.dataset_root / p).resolve()
    
    def _marker_from_column(self, col_name: str) -> str:
        """Extract marker name from column"""
        marker = re.sub(r"^protein_", "", col_name)
        marker = re.sub(r"_image$", "", marker)
        marker = marker.replace("_", "/").upper()
        return marker
    
    def _create_prompt(self, channel_names: List[str], genes: str, include_image: bool = True) -> dict:
        """
        Build a system + user message pair for signal/noise classification.

        When ``config.enable_thinking`` is True the system message is prefixed
        with ``<|think|>`` so the model emits a structured reasoning block
        (``<|channel>thought ... <channel|>``) before the JSON answer.

        Returns
        -------
        dict with keys 'system' and 'user'.
        """
        # ── system message ───────────────────────────────────────────────────────
        system_base = (
            "You are an expert computational pathologist specialising in "
            "10x Xenium spatial proteomics.  Follow every instruction precisely "
            "and return only the requested JSON."
        )
        system_msg = (
            f"{THINKING_SYSTEM_PREFIX} {system_base}"
            if self.config.enable_thinking
            else system_base
        )

        # ── user message ────────────────────────────────────────────────────────
        expr_block = ""
        if genes and self.config.include_expression_context:
            expr_block = (
                f"\n=== GENE EXPRESSION ===\n"
                f"{genes}\n"
                f"=== END EXPRESSION ===\n"
            )

        channel_block = ", ".join(channel_names)
        n_channels = len(channel_names)

        if include_image:
            user_msg = f"""Analyze this {n_channels}-channel immunofluorescence panel from 10x Xenium spatial proteomics.
Channels: {channel_block}
{expr_block}
Classify the signal:
1. Examine morphology and intensity across channels
2. Use gene expression as supporting context (not strict gating)
3. Return JSON: {{"call": "SIGNAL" or "NOISE", "confidence": 0.0-1.0, "reasoning": "brief explanation", "marker_context": "panel summary"}}"""
        else:
            user_msg = f"""Based on gene expression context for this {n_channels}-channel panel (no image provided):
Channels: {channel_block}
{expr_block}
Classify likely signal:
Return JSON: {{"call": "SIGNAL" or "NOISE", "confidence": 0.0-1.0, "reasoning": "brief explanation", "marker_context": "panel summary"}}"""

        return {"system": system_msg, "user": user_msg}
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Returns a CLIP-style contrastive pair:
        - Image features from the image itself
        - Positive text embedding (matching label)
        - Negative text embeddings (non-matching labels)
        """
        pair = self.pairs[idx]

        images = []
        for p in pair["image_paths"]:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception as e:
                logger.error(f"Failed to load image {p}: {e}")
                images.append(Image.new("RGB", self.config.image_size))

        channel_names = pair["channel_names"]
        genes = pair["genes"]

        # Create grounded (with image) and blind (without image) prompts
        prompts_grounded = self._create_prompt(channel_names, genes, include_image=True)
        prompts_blind = self._create_prompt(channel_names, genes, include_image=False)

        # Process inputs
        # Grounded input (with labeled multi-channel images)
        user_content_grounded = []
        for i, (name, img) in enumerate(zip(channel_names, images), start=1):
            user_content_grounded.append({"type": "text", "text": f"Image {i} stain/channel: {name}"})
            user_content_grounded.append({"type": "image", "image": img})
        user_content_grounded.append({"type": "text", "text": prompts_grounded["user"]})

        messages_grounded = [
            {"role": "system", "content": prompts_grounded["system"]},
            {"role": "user", "content": user_content_grounded},
        ]
        chat_text_grounded = self.processor.apply_chat_template(
            messages_grounded, tokenize=False, add_generation_prompt=True
        )
        inputs_grounded = self.processor(
            text=[chat_text_grounded], 
            images=images,
            padding=True, 
            return_tensors="pt"
        )

        # Blind input (without image)
        if self.config.enable_blind:
            messages_blind = [
                {"role": "system", "content": prompts_blind["system"]},
                {"role": "user", "content": prompts_blind["user"]},
            ]
            chat_text_blind = self.processor.apply_chat_template(
                messages_blind, tokenize=False, add_generation_prompt=True
            )
            inputs_blind = self.processor(
                text=[chat_text_blind],
                padding=True,
                return_tensors="pt"
            )
        else:
            inputs_blind = {
                "input_ids": inputs_grounded["input_ids"],
                "attention_mask": inputs_grounded["attention_mask"],
            }
        
        pv = inputs_grounded.get("pixel_values", None)
        ipids = inputs_grounded.get("image_position_ids", None)
        return {
            "input_ids_grounded": inputs_grounded["input_ids"].squeeze(0),
            "attention_mask_grounded": inputs_grounded["attention_mask"].squeeze(0),
            "pixel_values_grounded": pv.squeeze(0) if pv is not None else None,
            "image_position_ids_grounded": ipids.squeeze(0) if ipids is not None else None,
            "input_ids_blind": inputs_blind["input_ids"].squeeze(0),
            "attention_mask_blind": inputs_blind["attention_mask"].squeeze(0),
            "channel_names": "|".join(channel_names),
            "cell_id": pair["cell_id"],
        }


class CLIPContrastiveLoss(nn.Module):
    """CLIP-style contrastive loss for image-text pairs"""
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
    
    def forward(self, image_features, text_features_grounded, text_features_blind):
        """
        Compute contrastive loss between image and text modalities.
        
        Args:
            image_features: [batch_size, embedding_dim]
            text_features_grounded: [batch_size, embedding_dim] - grounded text (with image context)
            text_features_blind: [batch_size, embedding_dim] - blind text (no image context)
        
        Returns:
            Contrastive loss value
        """
        batch_size = image_features.shape[0]

        # Normalize features
        image_features = F.normalize(image_features, dim=-1)
        text_features_grounded = F.normalize(text_features_grounded, dim=-1)
        text_features_blind = F.normalize(text_features_blind, dim=-1)
        
        # Scaled logits
        logit_scale = self.logit_scale.exp()
        logits_ii = logit_scale * image_features @ image_features.t()  # [batch, batch]
        logits_ig = logit_scale * image_features @ text_features_grounded.t()  # [batch, batch]
        logits_ib = logit_scale * image_features @ text_features_blind.t()  # [batch, batch]
        
        # Positive pairs: image-text_grounded (diagonal should match)
        # Negative pairs: image-text_blind and image-other_images
        
        # Ground truth: positive pairs are diagonal elements
        labels = torch.arange(batch_size, device=image_features.device)
        
        # Image-text loss: image should be close to grounded text
        loss_i2tg = F.cross_entropy(logits_ig, labels)
        
        # Image-text blind loss: regularization to avoid overconfidence
        loss_i2tb = F.cross_entropy(logits_ib, labels)
        
        # Image-image loss: encourage separation
        loss_iim = F.cross_entropy(logits_ii, labels)
        
        # Combined loss
        loss = 0.7 * loss_i2tg + 0.2 * loss_i2tb + 0.1 * loss_iim
        
        return loss


class CLIPQLoRATrainer(Trainer):
    """Custom trainer with CLIP-style contrastive loss"""
    
    def __init__(self, *args, contrastive_loss_fn=None, contrastive_weight=0.7, **kwargs):
        super().__init__(*args, **kwargs)
        self.contrastive_loss_fn = contrastive_loss_fn
        self.contrastive_weight = contrastive_weight

    @staticmethod
    def _normalize_image_position_ids(image_position_ids: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Normalize image_position_ids to [B, T, 2] for Gemma4 vision tower.

        Some processors/collators produce [B, N_img, T_img, 2] for multi-image
        prompts. Gemma4 expects a flattened token axis [B, T_total, 2].
        """
        if image_position_ids is None:
            return None

        if image_position_ids.dim() == 4 and image_position_ids.shape[-1] == 2:
            bsz, n_img, t_img, two = image_position_ids.shape
            return image_position_ids.reshape(bsz, n_img * t_img, two)

        if image_position_ids.dim() == 3 and image_position_ids.shape[-1] == 2:
            return image_position_ids

        raise ValueError(
            f"Unexpected image_position_ids shape {tuple(image_position_ids.shape)}; "
            "expected [B, T, 2] or [B, N_img, T_img, 2]."
        )
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute combined loss: generation loss + contrastive loss
        """
        # Pop non-tensor metadata so it doesn't reach model.forward()
        inputs.pop("channel_names", None)
        inputs.pop("cell_id", None)

        # Prepare inputs
        input_ids_grounded = inputs.get("input_ids_grounded")
        attention_mask_grounded = inputs.get("attention_mask_grounded")
        input_ids_blind = inputs.get("input_ids_blind")
        attention_mask_blind = inputs.get("attention_mask_blind")
        pixel_values_grounded = inputs.get("pixel_values_grounded")
        image_position_ids_grounded = inputs.get("image_position_ids_grounded")
        image_position_ids_grounded = self._normalize_image_position_ids(image_position_ids_grounded)

        # Forward pass through model (grounded: image + text)
        outputs_grounded = model(
            input_ids=input_ids_grounded,
            attention_mask=attention_mask_grounded,
            pixel_values=pixel_values_grounded,
            image_position_ids=image_position_ids_grounded,
            output_hidden_states=True,
            return_dict=True,
        )

        # Image features: mean-pool hidden states weighted by attention mask.
        # This uses the model's own multimodal representation — far more informative
        # than raw pixel statistics — without requiring model-specific internals.
        all_hs_grounded = outputs_grounded.hidden_states[-1]  # [B, T, D]
        attn_weights = attention_mask_grounded.unsqueeze(-1).float()  # [B, T, 1]
        image_features = (all_hs_grounded * attn_weights).sum(dim=1) / attn_weights.sum(dim=1).clamp(min=1)

        # Text features: last-token hidden state (standard for causal LMs)
        text_features_grounded = all_hs_grounded[:, -1, :]  # [B, D]

        # Forward pass for blind inputs (text-only; no pixel_values).
        # When enable_blind=False the blind ids are a copy of the grounded ids and
        # still contain image-placeholder tokens — passing them without pixel_values
        # would crash. In that case reuse the grounded text features directly.
        blind_ids_are_grounded = torch.equal(input_ids_blind, input_ids_grounded)
        if blind_ids_are_grounded:
            text_features_blind = text_features_grounded.detach()
        else:
            outputs_blind = model(
                input_ids=input_ids_blind,
                attention_mask=attention_mask_blind,
                output_hidden_states=True,
                return_dict=True,
            )
            text_features_blind = outputs_blind.hidden_states[-1][:, -1, :]  # [B, D]

        # Compute contrastive loss
        if self.contrastive_loss_fn is not None:
            contrastive_loss = self.contrastive_loss_fn(
                image_features,
                text_features_grounded,
                text_features_blind,
            )
        else:
            contrastive_loss = torch.tensor(0.0, device=input_ids_grounded.device)

        # Generation loss: 0.0 when no ground-truth answer labels are available.
        # This dataset is self-supervised; contrastive loss is the primary objective.
        if "labels" in inputs:
            outputs_for_loss = model(
                input_ids=input_ids_grounded,
                attention_mask=attention_mask_grounded,
                pixel_values=pixel_values_grounded,
                image_position_ids=image_position_ids_grounded,
                labels=inputs["labels"],
                return_dict=True,
            )
            generation_loss = outputs_for_loss.loss
        else:
            generation_loss = torch.tensor(0.0, device=input_ids_grounded.device)

        # Combined loss (purely contrastive when no labels)
        loss = (1 - self.contrastive_weight) * generation_loss + self.contrastive_weight * contrastive_loss

        if return_outputs:
            return loss, type("Output", (), {"loss": loss})()
        return loss


def setup_model_and_processor(config: FinetuneConfig):
    """Load Gemma4 with 4-bit quantization and LoRA"""
    
    logger.info(f"Loading model: {config.model_id}")
    
    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype.split(".")[-1]),
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )
    
    # Load tokenizer and processor
    processor = AutoProcessor.from_pretrained(config.model_id, cache_dir=config.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, cache_dir=config.cache_dir)

    # Check model type to guard against Gemma4 + FlashAttention2 incompatibility.
    # Gemma4 uses head_dim > 256 in some attention layers; FA2 only supports <= 256.
    try:
        _cfg = AutoConfig.from_pretrained(config.model_id, cache_dir=config.cache_dir)
        model_type = getattr(_cfg, "model_type", "")
    except Exception:
        model_type = ""

    attn_impl = "sdpa"  # Default: PyTorch SDPA (faster than eager, broadly compatible)
    if config.use_flash_attention:
        flash_attn_available = importlib.util.find_spec("flash_attn") is not None
        if flash_attn_available and torch.cuda.is_available():
            gpu_major_cc = torch.cuda.get_device_capability()[0]
            if model_type == "gemma4":
                logger.warning(
                    "Gemma4 uses attention head_dim > 256, which FlashAttention2 does not "
                    "support. Falling back to sdpa."
                )
            elif gpu_major_cc >= 8:
                attn_impl = config.attn_implementation
                logger.info(f"Using attention implementation: {attn_impl}")
            else:
                logger.warning(
                    f"GPU compute capability {gpu_major_cc} < 8; FlashAttention2 not supported. "
                    "Falling back to sdpa."
                )
        else:
            logger.warning(
                "flash_attn package or CUDA not available. Falling back to sdpa."
            )
    else:
        logger.info("Flash attention disabled by config; using sdpa.")

    # Load model with quantization
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            cache_dir=config.cache_dir,
            attn_implementation=attn_impl,
        )
    except Exception as e:
        if attn_impl != "sdpa":
            logger.warning(
                f"Failed to load model with {attn_impl} ({e}). Retrying with sdpa."
            )
            model = AutoModelForCausalLM.from_pretrained(
                config.model_id,
                quantization_config=bnb_config,
                device_map="auto",
                cache_dir=config.cache_dir,
                attn_implementation="sdpa",
            )
        else:
            raise

    # Prepare model for k-bit training
    # use_cache=False is required: KV-cache is incompatible with gradient checkpointing.
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    # Enable gradient checkpointing to reduce activation memory (critical for 29-image batches)
    model.gradient_checkpointing_enable()

    # Setup LoRA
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


def xenium_data_collator(batch: List[Dict]) -> Dict:
    """Collate Xenium samples, handling string metadata and optional pixel_values.

    The default HuggingFace collator cannot handle:
      - string fields ("channel_names", "cell_id")
      - variable-length sequences (right-pad them here)
      - pixel_values that may be None
    """
    # Remove string fields before tensor collation
    channel_names_list = [item.pop("channel_names") for item in batch]
    cell_id_list = [item.pop("cell_id") for item in batch]

    # Handle pixel_values separately (may be None when model lacks a vision encoder output)
    pixel_values_list = [item.pop("pixel_values_grounded") for item in batch]
    has_pixels = all(pv is not None for pv in pixel_values_list)
    image_position_ids_list = [item.pop("image_position_ids_grounded") for item in batch]
    has_image_position_ids = all(ipids is not None for ipids in image_position_ids_list)

    # Right-pad variable-length 1-D token tensors with 0 (pad_token / masked attention)
    pad_specs = {
        "input_ids_grounded": 0,
        "attention_mask_grounded": 0,
        "input_ids_blind": 0,
        "attention_mask_blind": 0,
    }
    collated: Dict = {}
    for key, pad_val in pad_specs.items():
        tensors = [item[key] for item in batch]
        max_len = max(t.shape[0] for t in tensors)
        collated[key] = torch.stack(
            [F.pad(t, (0, max_len - t.shape[0]), value=pad_val) for t in tensors]
        )

    collated["pixel_values_grounded"] = torch.stack(pixel_values_list) if has_pixels else None
    if has_image_position_ids:
        image_position_ids = torch.stack(image_position_ids_list)
        # Normalize to [B, T, 2] so Gemma4 vision position embeddings receive
        # the expected rank after one-hot expansion.
        if image_position_ids.dim() == 4 and image_position_ids.shape[-1] == 2:
            bsz, n_img, t_img, two = image_position_ids.shape
            image_position_ids = image_position_ids.reshape(bsz, n_img * t_img, two)
        collated["image_position_ids_grounded"] = image_position_ids
    else:
        collated["image_position_ids_grounded"] = None
    collated["channel_names"] = channel_names_list
    collated["cell_id"] = cell_id_list
    return collated


def main(config: Optional[FinetuneConfig] = None):
    """Main training loop"""
    
    if config is None:
        config = FinetuneConfig()
    
    logger.info("="*80)
    logger.info("CLIP-style QLoRA Finetuning for Gemma4")
    logger.info("="*80)
    logger.info(f"Config: {config}")
    logger.info("="*80)
    
    # Set seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Setup model and processor
    model, processor, tokenizer = setup_model_and_processor(config)
    
    # Load datasets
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
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Setup training arguments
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
        optim="paged_adamw_8bit",  # Memory-efficient optimizer
        bf16=(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
        fp16=(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8),
    )
    
    # Setup contrastive loss and move to the same device as the model so
    # logit_scale is under the optimizer from the start (no stale CPU reference).
    _model_device = next(model.parameters()).device
    contrastive_loss_fn = CLIPContrastiveLoss(temperature=config.temperature).to(_model_device)

    # Setup trainer
    trainer = CLIPQLoRATrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=xenium_data_collator,
        contrastive_loss_fn=contrastive_loss_fn,
        contrastive_weight=config.contrastive_weight,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    final_model_dir = Path(config.output_dir) / "final"
    final_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    
    logger.info(f"Final model saved to: {final_model_dir}")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    logger.info(f"Test results: {test_results}")
    
    # Save test results
    with open(Path(config.output_dir) / "test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)
    
    logger.info("="*80)
    logger.info("Training complete!")
    logger.info("="*80)


if __name__ == "__main__":
    config = FinetuneConfig()
    
    # Command-line arguments can override config
    if len(sys.argv) > 1:
        import json
        with open(sys.argv[1], "r") as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
    
    main(config)
