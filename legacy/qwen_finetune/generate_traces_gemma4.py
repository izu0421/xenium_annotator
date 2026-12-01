"""

Generate per-cell reasoning traces using Gemma-4-31B-it for Xenium signal/noise.

For each sampled cell: feeds all 30 images (DAPI + 29 proteins) + top expressed genes
in a single prompt. Asks Gemma-4 to return per-marker calls + whole-cell summary JSON.

Output: JSONL file, one record per cell (suitable for finetuning Qwen).

Usage:
    # Single run (all 5000 cells)
    python generate_traces_gemma4.py --n-cells 5000

    # SLURM array (5 parallel jobs × 1000 cells)
    python generate_traces_gemma4.py --n-cells 5000 --chunk-id $SLURM_ARRAY_TASK_ID --n-chunks 5

Features:
    - 4-bit quantisation (BitsAndBytes) so 31B fits on one A100-80 GB
    - Checkpoint/resume: skips cell_ids already present in the output JSONL
    - Thinking mode enabled for richer reasoning (thinking block is stripped from target)
"""

import argparse
import importlib.util
import inspect
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_ID = "google/gemma-4-31b-it"
CACHE_DIR = "/home/yzy21/yy/huggingface"
DATASET_ROOT = Path("dt_out/dl_dataset")
DEFAULT_OUTPUT = Path("dt_out/traces_5k.jsonl")
SEED = 42

ENABLE_THINKING = True
THINKING_RE = re.compile(r"<\|channel>thought\s*(.*?)\s*<channel\|>", re.DOTALL)

SYSTEM_PROMPT = (
    "You are an expert computational pathologist reviewing 10x Xenium spatial proteomics. "
    "Follow instructions carefully and return the requested JSON only."
)


def _apply_chat_template_with_thinking(client, messages: list) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        sig = inspect.signature(client.apply_chat_template)
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = ENABLE_THINKING
    except Exception:
        pass
    return client.apply_chat_template(messages, **kwargs)


def _build_generate_kwargs(model, max_new_tokens: int) -> dict:
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    try:
        sig = inspect.signature(model.generate)
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = ENABLE_THINKING
    except Exception:
        pass
    return kwargs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def marker_from_col(col: str) -> str:
    m = re.sub(r"^protein_", "", col)
    m = re.sub(r"_image$", "", m)
    return m.replace("_", "/").upper()


def resolve_path(rel: str, base: Path = DATASET_ROOT) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (base / p).resolve()


def split_thinking(text: str):
    text = (text or "").strip()
    m = THINKING_RE.search(text)
    if m:
        return m.group(1).strip(), text[m.end():].strip()
    for pat in [
        re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE),
        re.compile(r"<\|channel\|>thought\s*(.*?)\s*<\|endchannel\|>", re.DOTALL),
    ]:
        m2 = pat.search(text)
        if m2:
            return m2.group(1).strip(), (text[:m2.start()] + text[m2.end():]).strip()
    return "", text


def extract_json(text: str):
    """Extract the last valid JSON object from text."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    end = len(text) - 1
    while end >= 0 and text[end] != "}":
        end -= 1
    if end == -1:
        return None
    depth = 0
    for i in range(end, -1, -1):
        if text[i] == "}":
            depth += 1
        elif text[i] == "{":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[i : end + 1])
                except Exception:
                    break
    return None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: str, cache_dir: str):
    logger.info(f"Loading model: {model_id}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    config = AutoConfig.from_pretrained(model_id, cache_dir=cache_dir)
    model_type = getattr(config, "model_type", "")
    flash_ok = importlib.util.find_spec("flash_attn") is not None
    # Gemma 4 has large head_dim in some layers — skip flash_attn
    attn_impl = "sdpa" if model_type == "gemma4" else ("flash_attention_2" if flash_ok else "sdpa")
    logger.info(f"attn_implementation: {attn_impl}")

    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        cache_dir=cache_dir,
        attn_implementation=attn_impl,
    )
    model.eval()
    logger.info("Model loaded.")
    return model, processor, tokenizer


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

CELL_PROMPT_TEMPLATE = """\
Analyze this {n_channels}-channel immunofluorescence panel from 10x Xenium spatial proteomics.
Channels (in order): {channel_list}

{expr_block}

For EACH channel, classify whether it shows real protein expression (SIGNAL) \
or background/artefact (NOISE) for this individual cell.
Then provide a whole-cell interpretation.

INSTRUCTIONS:
1. Judge primarily by image evidence: staining intensity, morphological plausibility, spatial localisation.
2. Use gene expression only as broad biological context.
3. If image evidence is strong, call SIGNAL even if the RNA context is weak.

Return ONLY valid JSON with this exact structure:
{{
  "markers": {{
    "CHANNEL_NAME": {{"call": "SIGNAL" or "NOISE", "reasoning": "<=20 words"}},
    ...
  }},
  "cell_type": "macrophage / T-cell / epithelial / fibroblast / endothelial / other",
  "summary": "<=50 words describing cell identity and key marker positivity"
}}
"""


def run_inference(model, processor, tokenizer, image_paths: list, channel_names: list, genes: str) -> dict:
    n = len(image_paths)
    expr_block = (
        f"=== GENE EXPRESSION ===\n{genes}\n=== END EXPRESSION ===" if genes.strip() else ""
    )
    prompt = CELL_PROMPT_TEMPLATE.format(
        n_channels=n,
        channel_list=", ".join(channel_names),
        expr_block=expr_block,
    )

    images = [Image.open(p).convert("RGB") for p in image_paths]

    user_content = []
    for idx, (name, img) in enumerate(zip(channel_names, images), start=1):
        user_content.append({"type": "text", "text": f"Image {idx} ({name}):"})
        user_content.append({"type": "image", "image": img})
    user_content.append({"type": "text", "text": prompt})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    has_vision = hasattr(processor, "image_processor")
    if has_vision:
        chat_text = _apply_chat_template_with_thinking(processor, messages)
        inputs = processor(text=[chat_text], images=images, padding=True, return_tensors="pt")
    else:
        chat_text = _apply_chat_template_with_thinking(tokenizer, messages)
        inputs = tokenizer(text=[chat_text], padding=True, return_tensors="pt")

    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(**inputs, **_build_generate_kwargs(model, 3000))

    decode_client = processor if has_vision else tokenizer
    trimmed = generated_ids[:, inputs["input_ids"].shape[1]:]
    raw = decode_client.batch_decode(trimmed, skip_special_tokens=True)[0]
    return raw


def parse_response(raw: str, channel_names: list) -> dict:
    thinking, answer = split_thinking(raw)
    obj = extract_json(answer) or extract_json(raw) or {}

    markers_raw = obj.get("markers", {})
    markers = {}
    for ch in channel_names:
        entry = markers_raw.get(ch, {})
        call = str(entry.get("call", "")).upper()
        if call not in {"SIGNAL", "NOISE"}:
            call = "NOISE"
        markers[ch] = {
            "call": call,
            "reasoning": str(entry.get("reasoning", "")).strip() or "No reasoning.",
        }

    return {
        "markers": markers,
        "cell_type": str(obj.get("cell_type", "unknown")).strip(),
        "summary": str(obj.get("summary", "")).strip(),
        "thinking": thinking[:500],
        "raw_response": raw,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_done_ids(output_path: Path) -> set:
    done = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add(rec["cell_id"])
                except Exception:
                    pass
    return done


def main():
    parser = argparse.ArgumentParser(description="Generate Gemma-4-31B reasoning traces for Xenium cells")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--cache-dir", default=CACHE_DIR)
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT))
    parser.add_argument("--master-sheet", default="master_sheet.csv")
    parser.add_argument("--n-cells", type=int, default=5000, help="Total cells to sample")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--chunk-id", type=int, default=None, help="SLURM array task id (0-indexed)")
    parser.add_argument("--n-chunks", type=int, default=1, help="Total number of SLURM array tasks")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_path = Path(args.output)

    # For SLURM arrays: shard the output
    if args.chunk_id is not None and args.n_chunks > 1:
        stem = output_path.stem
        output_path = output_path.with_name(f"{stem}_chunk{args.chunk_id}{output_path.suffix}")
        logger.info(f"SLURM array mode: chunk {args.chunk_id}/{args.n_chunks}, output: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load master sheet and sample cells
    master = pd.read_csv(dataset_root / args.master_sheet)
    all_img_cols = [c for c in master.columns if c.endswith("_image")]
    dapi_col = [c for c in all_img_cols if c.lower() == "dapi_image"]
    protein_cols = [c for c in all_img_cols if c.lower() != "dapi_image"]

    all_cols = (dapi_col + protein_cols)[:30]  # DAPI + up to 29 proteins
    valid = master.dropna(subset=all_cols, how="any")

    rng = np.random.RandomState(args.seed)
    sampled = valid.sample(n=min(args.n_cells, len(valid)), random_state=rng).reset_index(drop=True)
    logger.info(f"Sampled {len(sampled)} cells from {len(valid)} valid rows")

    # Shard for SLURM array
    if args.chunk_id is not None and args.n_chunks > 1:
        chunk_size = int(np.ceil(len(sampled) / args.n_chunks))
        start = args.chunk_id * chunk_size
        end = min(start + chunk_size, len(sampled))
        sampled = sampled.iloc[start:end].reset_index(drop=True)
        logger.info(f"Chunk {args.chunk_id}: processing rows {start}–{end} ({len(sampled)} cells)")

    # Resume: skip already processed
    done_ids = load_done_ids(output_path)
    logger.info(f"Already processed: {len(done_ids)} cells")
    to_process = sampled[~sampled["cell_id"].isin(done_ids)].reset_index(drop=True)
    logger.info(f"Remaining: {len(to_process)} cells")

    if len(to_process) == 0:
        logger.info("All cells already processed. Exiting.")
        return

    # Load model
    model, processor, tokenizer = load_model(args.model_id, args.cache_dir)

    channel_names = [marker_from_col(c) for c in all_cols]

    errors = 0
    with open(output_path, "a") as fout:
        for i, row in to_process.iterrows():
            cell_id = row["cell_id"]
            genes = str(row.get("genes", "")).strip() if pd.notna(row.get("genes", "")) else ""

            image_paths = []
            for col in all_cols:
                rel = row[col]
                p = resolve_path(str(rel), dataset_root)
                image_paths.append(p)

            missing = [str(p) for p in image_paths if not p.exists()]
            if missing:
                logger.warning(f"[{i}] Skipping {cell_id}: missing {len(missing)} images: {missing[:2]}")
                errors += 1
                continue

            try:
                raw = run_inference(model, processor, tokenizer, image_paths, channel_names, genes)
                parsed = parse_response(raw, channel_names)
            except Exception as exc:
                logger.error(f"[{i}] Inference failed for {cell_id}: {exc}")
                errors += 1
                continue

            record = {
                "cell_id": cell_id,
                "genes": genes,
                "image_paths": {ch: str(p) for ch, p in zip(channel_names, image_paths)},
                "markers": parsed["markers"],
                "cell_type": parsed["cell_type"],
                "summary": parsed["summary"],
                "thinking": parsed["thinking"],
                "raw_response": parsed["raw_response"],
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()

            if (i + 1) % 50 == 0:
                logger.info(f"Progress: {i + 1}/{len(to_process)} cells processed, {errors} errors")

    logger.info(f"Done. Processed {len(to_process) - errors}/{len(to_process)} cells. Errors: {errors}")
    logger.info(f"Output: {output_path}")


if __name__ == "__main__":
    main()
