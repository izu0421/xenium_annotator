"""
Compare zero-shot Qwen2.5-VL vs QLoRA-finetuned Qwen2.5-VL on Xenium data.

This script runs both models on the same image-marker samples and reports:
- call agreement rate
- confidence deltas (finetuned - zero-shot)
- per-marker comparison summary

Usage example:
    python compare_zeroshot_finetuned.py \
      --num-samples 100 \
      --master-sheet dt_out/dl_dataset/master_sheet_train.csv \
      --dataset-root dt_out/dl_dataset \
      --checkpoint qwen_qlora_checkpoints/final
"""

import argparse
import importlib.util
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from PIL import Image
from peft import PeftConfig, PeftModel
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert computational pathologist specializing in "
    "10x Xenium spatial proteomics. Follow every instruction precisely "
    "and return only valid JSON."
)


def _build_user_prompt(marker_name: str, genes: str) -> str:
    expr_block = f"\n=== GENE EXPRESSION ===\n{genes}\n=== END EXPRESSION ===" if genes else ""
    return f"""Analyze this {marker_name} immunofluorescence image from 10x Xenium spatial proteomics.
{expr_block}

Classify the signal. Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation"
}}"""


def _safe_float(value, default: float = 0.5) -> float:
    try:
        out = float(value)
        return max(0.0, min(1.0, out))
    except Exception:
        return default


def _parse_response(response: str) -> Dict:
    response = (response or "").strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, flags=re.DOTALL)
    if fenced:
        json_str = fenced.group(1)
    else:
        start = response.find("{")
        end = response.rfind("}")
        json_str = response[start:end + 1] if (start != -1 and end != -1 and end > start) else "{}"

    try:
        parsed = json.loads(json_str)
    except Exception:
        parsed = {}

    call = str(parsed.get("call", "")).upper().strip()
    if call not in {"SIGNAL", "NOISE"}:
        upper = response.upper()
        call = "SIGNAL" if "SIGNAL" in upper and "NOISE" not in upper else "NOISE"

    return {
        "call": call,
        "confidence": _safe_float(parsed.get("confidence", 0.5), default=0.5),
        "reasoning": str(parsed.get("reasoning", "No reasoning"))[:300],
        "raw": response,
    }


def _resolve_attn_implementation(use_flash_attention: bool) -> str:
    if not use_flash_attention:
        return "sdpa"
    if not torch.cuda.is_available():
        return "sdpa"
    if torch.cuda.get_device_capability()[0] < 8:
        return "sdpa"
    if importlib.util.find_spec("flash_attn") is None:
        return "sdpa"
    return "flash_attention_2"


def _marker_from_col(col_name: str) -> str:
    marker = re.sub(r"^protein_", "", col_name)
    marker = re.sub(r"_image$", "", marker)
    return marker.replace("_", "/").upper()


class ZeroShotQwen:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        cache_dir: Optional[str] = None,
        use_flash_attention: bool = True,
    ):
        self.model_id = model_id
        # self.cache_dir = cache_dir or "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/huggingface"
        self.cache_dir = cache_dir or "/home/yzy21/yy/huggingface"
        self.attn_impl = _resolve_attn_implementation(use_flash_attention)

        logger.info(f"Loading zero-shot model: {model_id} (attn={self.attn_impl})")
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=self.cache_dir,
            device_map="auto",
            attn_implementation=self.attn_impl,
            torch_dtype="auto",
        )
        self.model.eval()

    def infer(self, image_path: str, marker_name: str, genes: str = "") -> Dict:
        image = Image.open(image_path).convert("RGB")
        prompt = _build_user_prompt(marker_name, genes)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
        ]

        chat_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[chat_text], images=[image], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )[0]
        return _parse_response(decoded)


class FinetunedQwen:
    def __init__(
        self,
        checkpoint_dir: str = "qwen_qlora_checkpoints/final",
        cache_dir: Optional[str] = None,
        use_flash_attention: bool = True,
    ):
        self.checkpoint_dir = checkpoint_dir
        # self.cache_dir = cache_dir or "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/huggingface"
        self.cache_dir = cache_dir or "/home/yzy21/yy/huggingface"
        self.attn_impl = _resolve_attn_implementation(use_flash_attention)

        logger.info(f"Loading finetuned model: {checkpoint_dir} (attn={self.attn_impl})")
        peft_cfg = PeftConfig.from_pretrained(checkpoint_dir)
        base_model_id = peft_cfg.base_model_name_or_path
        logger.info(f"Resolved base model for adapter: {base_model_id}")

        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_id,
            cache_dir=self.cache_dir,
            device_map="auto",
            attn_implementation=self.attn_impl,
            torch_dtype="auto",
        )
        self.model = PeftModel.from_pretrained(base_model, checkpoint_dir)
        self.processor = AutoProcessor.from_pretrained(checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.model.eval()

    def infer(self, image_path: str, marker_name: str, genes: str = "") -> Dict:
        image = Image.open(image_path).convert("RGB")
        prompt = _build_user_prompt(marker_name, genes)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
        ]

        chat_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[chat_text], images=[image], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )[0]
        return _parse_response(decoded)


def compare_models(
    master_sheet_path: str,
    dataset_root: str,
    output_file: str,
    num_samples: int,
    zeroshot_model_id: str,
    checkpoint_dir: str,
    cache_dir: Optional[str],
    use_flash_attention: bool,
) -> pd.DataFrame:
    if cache_dir:
        # Keep hub/cache writes off small home disks.
        os.environ["HF_HOME"] = cache_dir
        os.environ["TRANSFORMERS_CACHE"] = cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(Path(cache_dir) / "hub")

    df = pd.read_csv(master_sheet_path)
    image_cols = [c for c in df.columns if c.startswith("protein_") and c.endswith("_image")]
    if not image_cols:
        raise ValueError("No protein image columns found in master sheet")

    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Finetuned checkpoint not found: {checkpoint_dir}")

    zeroshot = ZeroShotQwen(
        model_id=zeroshot_model_id,
        cache_dir=cache_dir,
        use_flash_attention=use_flash_attention,
    )
    finetuned = FinetunedQwen(
        checkpoint_dir=checkpoint_dir,
        cache_dir=cache_dir,
        use_flash_attention=use_flash_attention,
    )

    dataset_root_path = Path(dataset_root)
    results = []
    n_done = 0

    for idx, row in df.iterrows():
        if n_done >= num_samples:
            break

        cell_id = row.get("cell_id", f"cell_{idx}")
        genes = str(row.get("genes", "")).strip() if "genes" in df.columns else ""

        for col in image_cols:
            if n_done >= num_samples:
                break
            if pd.isna(row[col]):
                continue

            image_path = dataset_root_path / str(row[col])
            if not image_path.exists():
                continue

            marker_name = _marker_from_col(col)
            logger.info(f"[{n_done + 1}/{num_samples}] {cell_id} / {marker_name}")

            try:
                zs = zeroshot.infer(str(image_path), marker_name, genes)
                ft = finetuned.infer(str(image_path), marker_name, genes)
            except Exception as exc:
                logger.warning(f"Inference failed for {image_path}: {exc}")
                continue

            results.append({
                "cell_id": cell_id,
                "marker": marker_name,
                "image_path": str(image_path),
                "zeroshot_call": zs["call"],
                "zeroshot_confidence": zs["confidence"],
                "finetuned_call": ft["call"],
                "finetuned_confidence": ft["confidence"],
                "agreement": zs["call"] == ft["call"],
                "confidence_improvement": ft["confidence"] - zs["confidence"],
                "zeroshot_reasoning": zs["reasoning"],
                "finetuned_reasoning": ft["reasoning"],
            })
            n_done += 1

    results_df = pd.DataFrame(results)
    if results_df.empty:
        raise RuntimeError("No valid comparison rows were produced.")

    results_df.to_csv(output_file, index=False)
    logger.info(f"Saved comparison rows to: {output_file}")

    logger.info("=" * 80)
    logger.info("COMPARISON SUMMARY: Zero-shot vs QLoRA-Finetuned Qwen2.5-VL")
    logger.info("=" * 80)
    logger.info(f"Samples compared: {len(results_df)}")
    logger.info(f"Agreement: {100 * results_df['agreement'].mean():.2f}%")
    logger.info(f"Zero-shot mean confidence: {results_df['zeroshot_confidence'].mean():.4f}")
    logger.info(f"Finetuned mean confidence: {results_df['finetuned_confidence'].mean():.4f}")
    logger.info(
        "Mean confidence improvement (finetuned - zero-shot): "
        f"{results_df['confidence_improvement'].mean():+.4f}"
    )

    marker_summary = (
        results_df.groupby("marker", as_index=False)
        .agg(
            n=("marker", "count"),
            agreement_rate=("agreement", "mean"),
            zeroshot_conf=("zeroshot_confidence", "mean"),
            finetuned_conf=("finetuned_confidence", "mean"),
            conf_delta=("confidence_improvement", "mean"),
        )
        .sort_values("n", ascending=False)
    )
    marker_out = str(Path(output_file).with_suffix("")) + "_marker_summary.csv"
    marker_summary.to_csv(marker_out, index=False)
    logger.info(f"Saved per-marker summary to: {marker_out}")

    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare zero-shot vs finetuned Qwen2.5-VL")
    parser.add_argument("--master-sheet", default="dt_out/dl_dataset/master_sheet_train.csv")
    parser.add_argument("--dataset-root", default="dt_out/dl_dataset")
    parser.add_argument("--output-file", default="comparison_qwen_zeroshot_vs_finetuned.csv")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--zeroshot-model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--checkpoint", default="qwen_qlora_checkpoints/final")
    # parser.add_argument("--cache-dir", default="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/huggingface")
    parser.add_argument("--cache-dir", default="/home/yzy21/yy/huggingface")
    parser.add_argument("--no-flash-attn", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    logger.info("=" * 80)
    logger.info("Zero-shot vs QLoRA-Finetuned Qwen2.5-VL Comparison")
    logger.info("=" * 80)

    compare_models(
        master_sheet_path=args.master_sheet,
        dataset_root=args.dataset_root,
        output_file=args.output_file,
        num_samples=args.num_samples,
        zeroshot_model_id=args.zeroshot_model_id,
        checkpoint_dir=args.checkpoint,
        cache_dir=args.cache_dir,
        use_flash_attention=(not args.no_flash_attn),
    )

    logger.info("Comparison complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
