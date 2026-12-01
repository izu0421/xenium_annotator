"""
Generative QLoRA Finetuning for Qwen2.5-VL on Xenium Signal/Noise Classification.

Trains Qwen2.5-VL-7B to reproduce per-marker calls + whole-cell summaries generated
by Gemma-4-31B (knowledge distillation / SFT on teacher traces).

Training objective: pure next-token prediction (generation loss only, no contrastive).
Input  (user):      30 images (DAPI + 29 proteins) + gene expression
Target (assistant): JSON with per-marker calls + cell_type + summary

Usage:
    python finetune_qwen_generative.py [config.json]
"""

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field

# ── HuggingFace cache (must be set before any HF imports) ──────────────────────
os.environ.setdefault("HF_HOME",     "/home/yzy21/yy/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/home/yzy21/yy/huggingface/datasets")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/yzy21/yy/huggingface")
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # Model
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    cache_dir: str = "/home/yzy21/yy/huggingface"
    # Device: pin to a specific GPU to avoid spreading across GPUs.
    # H100 servers: use 'cuda:2' (GPUs 0 and 2 are free; GPU 1 is occupied).
    device: str = "cuda:2"

    # Quantisation
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    # double_quant=True triggers a CUDA device-side assert in bitsandbytes 0.49
    # on H100 GPUs — keep False until bnb is updated.
    bnb_4bit_use_double_quant: bool = False

    # LoRA
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Data
    traces_path: str = "dt_out/traces_5k.jsonl"   # merged JSONL; chunk files auto-merged if present
    dataset_root: str = "dt_out/dl_dataset"        # image root for relative paths
    val_fraction: float = 0.1
    max_new_tokens_target: int = 1024              # max tokens in the JSON target
    max_seq_length: int = 12288                    # safety cap for the whole sequence

    # Training
    output_dir: str = "qwen_generative_checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8          # effective batch ≈ 8 cells
    per_device_eval_batch_size: int = 1
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 25
    save_steps: int = 200
    eval_steps: int = 200
    save_total_limit: int = 3
    seed: int = 42
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert computational pathologist reviewing 10x Xenium spatial proteomics. "
    "Follow instructions carefully and return the requested JSON only."
)

INSTRUCTION = """\
Analyze this {n_channels}-channel immunofluorescence panel from 10x Xenium spatial proteomics.
Channels (in order): {channel_list}

{expr_block}

For EACH channel, classify whether it shows real protein expression (SIGNAL) or background/artefact (NOISE).
Then provide a whole-cell interpretation.

Return ONLY valid JSON:
{{
  "markers": {{
    "CHANNEL_NAME": {{"call": "SIGNAL" or "NOISE", "confidence": 0.0-1.0, "reasoning": "<=20 words"}},
    ...
  }},
  "cell_type": "macrophage / T-cell / epithelial / fibroblast / endothelial / other",
  "summary": "<=50 words describing cell identity and key marker positivity"
}}
"""


def build_user_content(channel_names: List[str], images: List[Image.Image], genes: str) -> list:
    expr_block = (
        f"=== GENE EXPRESSION ===\n{genes}\n=== END EXPRESSION ===" if genes.strip() else ""
    )
    instruction = INSTRUCTION.format(
        n_channels=len(channel_names),
        channel_list=", ".join(channel_names),
        expr_block=expr_block,
    )
    content = []
    for idx, (name, img) in enumerate(zip(channel_names, images), start=1):
        content.append({"type": "text", "text": f"Image {idx} ({name}):"})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": instruction})
    return content


def build_target_json(record: dict, channel_names: List[str]) -> str:
    """Reconstruct clean JSON from a trace record (strips thinking/raw fields)."""
    markers_out = {}
    for ch in channel_names:
        entry = record["markers"].get(ch, {})
        markers_out[ch] = {
            "call": entry.get("call", "NOISE"),
            "confidence": entry.get("confidence", 0.5),
            "reasoning": entry.get("reasoning", ""),
        }
    out = {
        "markers": markers_out,
        "cell_type": record.get("cell_type", "unknown"),
        "summary": record.get("summary", ""),
    }
    return json.dumps(out, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TraceSFTDataset(Dataset):
    """
    SFT dataset built from Gemma-4 reasoning traces.

    Each item returns a fully tokenised dict:
        input_ids, attention_mask, labels, pixel_values, image_grid_thw

    Labels have -100 for all prompt (user+system) tokens; only the assistant
    JSON response tokens are supervised.
    """

    def __init__(
        self,
        records: List[dict],
        processor,
        tokenizer,
        config: Config,
        dataset_root: Path,
    ):
        self.records = records
        self.processor = processor
        self.tokenizer = tokenizer
        self.config = config
        self.dataset_root = dataset_root

    def __len__(self):
        return len(self.records)

    def _resolve(self, path_str: str) -> Path:
        p = Path(path_str)
        return p if p.is_absolute() else (self.dataset_root / p).resolve()

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]

        # Collect images in canonical channel order (same order as image_paths dict)
        channel_names = list(record["image_paths"].keys())
        image_paths = [self._resolve(record["image_paths"][ch]) for ch in channel_names]

        try:
            images = [Image.open(p).convert("RGB") for p in image_paths]
        except Exception as exc:
            logger.error(f"Failed loading images for {record['cell_id']}: {exc}")
            raise

        genes = record.get("genes", "")
        target_json = build_target_json(record, channel_names)

        # ── Build full conversation ──────────────────────────────────────
        user_content = build_user_content(channel_names, images, genes)
        messages_with_response = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
            {"role": "assistant", "content": target_json},
        ]
        messages_prompt_only = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ]

        # ── Tokenise full sequence (prompt + response) ───────────────────
        full_text = self.processor.apply_chat_template(
            messages_with_response, tokenize=False, add_generation_prompt=False
        )
        full_enc = self.processor(
            text=[full_text],
            images=images,
            padding=False,
            return_tensors="pt",
        )

        # ── Tokenise prompt only to find the boundary ────────────────────
        prompt_text = self.processor.apply_chat_template(
            messages_prompt_only, tokenize=False, add_generation_prompt=True
        )
        prompt_enc = self.processor(
            text=[prompt_text],
            images=images,
            padding=False,
            return_tensors="pt",
        )
        prompt_len = prompt_enc["input_ids"].shape[1]

        # ── Build labels: -100 for prompt, actual ids for response ────────
        input_ids = full_enc["input_ids"].squeeze(0)
        labels = input_ids.clone()
        labels[:prompt_len] = -100

        if input_ids.shape[0] > self.config.max_seq_length:
            logger.warning(
                f"Sequence length {input_ids.shape[0]} > max_seq_length "
                f"{self.config.max_seq_length}, truncating."
            )
            input_ids = input_ids[: self.config.max_seq_length]
            labels = labels[: self.config.max_seq_length]

        result = {
            "input_ids": input_ids,
            "attention_mask": full_enc["attention_mask"].squeeze(0)[: len(input_ids)],
            "labels": labels,
        }

        pv = full_enc.get("pixel_values")
        thw = full_enc.get("image_grid_thw")
        if pv is not None:
            result["pixel_values"] = pv.squeeze(0)
        if thw is not None:
            result["image_grid_thw"] = thw.squeeze(0)

        return result


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

def pad_to_max(tensors: List[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(t.shape[0] for t in tensors)
    padded = []
    for t in tensors:
        pad = torch.full((max_len - t.shape[0],), pad_value, dtype=t.dtype)
        padded.append(torch.cat([t, pad]))
    return torch.stack(padded)


def sft_collator(batch: List[dict]) -> dict:
    pad_id = 0  # will be overridden by tokenizer.pad_token_id in main

    input_ids = pad_to_max([b["input_ids"] for b in batch], pad_id)
    attention_mask = pad_to_max([b["attention_mask"] for b in batch], 0)
    labels = pad_to_max([b["labels"] for b in batch], -100)

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    if "pixel_values" in batch[0]:
        # pixel_values: each item is [total_patches, feature_dim]; concatenate along batch dim
        pv_list = [b["pixel_values"] for b in batch]
        if pv_list[0].dim() == 2:
            result["pixel_values"] = torch.cat(pv_list, dim=0)
        else:
            result["pixel_values"] = torch.stack(pv_list)

    if "image_grid_thw" in batch[0]:
        thw_list = [b["image_grid_thw"] for b in batch]
        if thw_list[0].dim() == 2:
            result["image_grid_thw"] = torch.cat(thw_list, dim=0)
        else:
            result["image_grid_thw"] = torch.stack(thw_list)

    return result


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def setup_model(config: Config):
    import importlib.util

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )

    flash_ok = importlib.util.find_spec("flash_attn") is not None
    is_ampere = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    attn_impl = "flash_attention_2" if (flash_ok and is_ampere) else "sdpa"
    logger.info(f"attn_implementation: {attn_impl}")

    processor = AutoProcessor.from_pretrained(config.model_id, cache_dir=config.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, cache_dir=config.cache_dir)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_id,
        quantization_config=bnb_cfg,
        device_map={"": config.device},   # pin to a single GPU; "auto" spreads across all
        cache_dir=config.cache_dir,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.lora_target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, processor, tokenizer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_traces(path: Path) -> List[dict]:
    records = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed line {i}: {e}")
    logger.info(f"Loaded {len(records)} traces from {path}")
    return records


def main(config: Optional[Config] = None):
    if config is None:
        config = Config()

    logger.info("=" * 70)
    logger.info("Generative QLoRA Finetuning — Qwen2.5-VL (SFT on Gemma-4 traces)")
    logger.info("=" * 70)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    traces_path = Path(config.traces_path)
    if not traces_path.exists():
        raise FileNotFoundError(
            f"Traces not found: {traces_path}\n"
            "Run generate_traces_gemma4.py first."
        )

    # Merge chunk files if the single file doesn't exist but chunks do
    chunk_files = sorted(traces_path.parent.glob(f"{traces_path.stem}_chunk*.jsonl"))
    if not traces_path.exists() and chunk_files:
        logger.info(f"Merging {len(chunk_files)} chunk files into {traces_path}")
        with open(traces_path, "w") as fout:
            for cf in chunk_files:
                with open(cf) as fin:
                    fout.write(fin.read())

    records = load_traces(traces_path)

    rng = np.random.RandomState(config.seed)
    idx = rng.permutation(len(records))
    n_val = max(1, int(len(records) * config.val_fraction))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    train_records = [records[i] for i in train_idx]
    val_records   = [records[i] for i in val_idx]
    logger.info(f"Train: {len(train_records)}  Val: {len(val_records)}")

    model, processor, tokenizer = setup_model(config)

    dataset_root = Path(config.dataset_root).resolve()

    # Make pad_token_id available to the collator
    pad_id = tokenizer.pad_token_id or 0

    def collator(batch):
        for b in batch:
            if "input_ids" in b:
                b["input_ids"] = b["input_ids"].clone()
        result = sft_collator(batch)
        # Fix pad token id now we have the tokenizer
        pad = pad_id
        for i, b_orig in enumerate(batch):
            orig_len = b_orig["input_ids"].shape[0]
            result["input_ids"][i, orig_len:] = pad
        return result

    train_ds = TraceSFTDataset(train_records, processor, tokenizer, config, dataset_root)
    val_ds   = TraceSFTDataset(val_records,   processor, tokenizer, config, dataset_root)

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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    logger.info("Starting training...")
    trainer.train()

    final_dir = Path(config.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info(f"Final model saved to: {final_dir}")


if __name__ == "__main__":
    cfg = Config()
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            for k, v in json.load(f).items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
    main(cfg)
