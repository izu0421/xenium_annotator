"""
Inference script for finetuned Gemma4 QLoRA model on Xenium data.
Provides utilities for signal/noise classification and evaluation.

Thinking mode
-------------
Enabled by passing enable_thinking=True (default).  The system prompt is
prefixed with the <|think|> tag, which instructs the model to output an
internal reasoning block before the final answer:

    <|channel>thought
    [internal step-by-step reasoning]
    <channel|>
    <final JSON answer>

The parsed reasoning block is returned under the key "thinking" in every
result dict.  When thinking mode is disabled the key is still present but
contains an empty string.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import pandas as pd
import numpy as np
from PIL import Image
from peft import AutoPeftModelForCausalLM
from transformers import AutoProcessor, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─── Thinking-mode helpers ────────────────────────────────────────────────────

# System prompt prefix that activates structured reasoning.
THINKING_SYSTEM_PREFIX = "<|think|>"

# Pattern that matches the thinking block the model emits.
# Format:  <|channel>thought\n [reasoning text] <channel|>
_THINKING_RE = re.compile(
    r"<\|channel>thought\s*(.*?)\s*<channel\|>",
    re.DOTALL,
)


def extract_thinking(raw: str) -> tuple[str, str]:
    """
    Split a model response into (thinking_block, final_answer).

    Returns
    -------
    thinking : str   – content inside <|channel>thought … <channel|>
    answer   : str   – everything after the closing <channel|> tag
                       (or the full string if no thinking block found)
    """
    match = _THINKING_RE.search(raw)
    if match:
        thinking = match.group(1).strip()
        answer = raw[match.end():].strip()
    else:
        thinking = ""
        answer = raw.strip()
    return thinking, answer


# ──────────────────────────────────────────────────────────────────────────────


class Gemma4QLoRAInference:
    """Inference wrapper for finetuned Gemma4 QLoRA model"""
    
    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_flash_attention: bool = True,
        enable_thinking: bool = True,
    ):
        self.enable_thinking = enable_thinking
        """
        Load finetuned model and processors.
        
        Args:
            checkpoint_dir: Path to finetuned model directory
            device: Device to load model on (cuda/cpu)
            use_flash_attention: Use flash attention for faster inference
            enable_thinking: Prepend <|think|> to the system prompt so the
                             model outputs a structured reasoning block before
                             the final answer.  Parsed thoughts are returned
                             in result["thinking"].
        """
        self.device = device
        logger.info(f"Loading model from: {checkpoint_dir}")
        
        # Load finetuned model (with LoRA adapters)
        self.model = AutoPeftModelForCausalLM.from_pretrained(
            checkpoint_dir,
            attn_implementation="flash_attention_2" if use_flash_attention else "eager",
            device_map="auto" if device == "cuda" else device,
        )
        
        # Load processor and tokenizer
        self.processor = AutoProcessor.from_pretrained(checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        
        self.model.eval()
        logger.info(f"Model loaded successfully (thinking_mode={'ON' if enable_thinking else 'OFF'})")

    def _system_prompt(self) -> str:
        """Return the system message content, including <|think|> when enabled."""
        base = (
            "You are an expert computational pathologist specialising in "
            "10x Xenium spatial proteomics.  Follow every instruction precisely "
            "and return only the requested JSON."
        )
        if self.enable_thinking:
            return f"{THINKING_SYSTEM_PREFIX} {base}"
        return base

    def _build_messages(self, user_content) -> list:
        """Wrap user content with the system message."""
        return [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user",   "content": user_content},
        ]

    def infer_signal_noise(
        self,
        image_path: Optional[str] = None,
        marker_name: str = "PROTEIN",
        genes: str = "",
        include_image: bool = True,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Dict:
        """
        Classify signal/noise for a single image.

        Args:
            image_path: Path to protein channel image (or None for blind prediction)
            marker_name: Name of the protein marker
            genes: Gene expression context as string
            include_image: Whether to include image in model input
            max_new_tokens: Max tokens to generate (increased when thinking is
                            enabled because the reasoning block consumes tokens)
            temperature: Sampling temperature
            top_p: Nucleus sampling p

        Returns:
            Dict with keys:
              call        – "SIGNAL" or "NOISE"
              confidence  – float 0-1
              reasoning   – final answer reasoning (from JSON)
              thinking    – full thinking block text (empty when mode is OFF)
              raw_response – complete raw model output
        """
        
        # Prepare prompt
        expr_block = f"\n=== GENE EXPRESSION ===\n{genes}\n=== END EXPRESSION ===" if genes else ""
        
        if include_image and image_path:
            prompt = f"""Analyze this {marker_name} immunofluorescence image from 10x Xenium spatial proteomics.
{expr_block}

Classify the signal. Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of image evidence"
}}"""
        else:
            prompt = f"""Based on gene expression for {marker_name} (no image provided):
{expr_block}

Classify likely signal. Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of expression evidence"
}}"""
        
        # Process input
        if include_image and image_path:
            image = Image.open(image_path).convert("RGB")
            messages = self._build_messages([
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ])
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[chat_text],
                images=[image],
                padding=True,
                return_tensors="pt"
            )
        else:
            messages = self._build_messages(prompt)
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[chat_text],
                padding=True,
                return_tensors="pt"
            )
        
        # Move to device
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode output
        decoded = self.processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )[0]
        
        # Parse response (thinking block + JSON answer)
        return self._parse_response(decoded)

    def _parse_response(self, response: str) -> Dict:
        """
        Parse the raw model output.

        When thinking mode is active the model wraps its internal reasoning in::

            <|channel>thought
            … step-by-step reasoning …
            <channel|>

        That block is extracted first; the remaining text is then parsed for
        the JSON answer.
        """
        response = (response or "").strip()

        # ── 1. Split off the thinking block ───────────────────────────────────
        thinking, answer_text = extract_thinking(response)
        if thinking:
            logger.debug(f"[thinking] {thinking[:120]}…")

        # ── 2. Extract JSON from the answer portion ────────────────────────────
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer_text, flags=re.DOTALL)
        if fenced:
            json_str = fenced.group(1)
        else:
            start = answer_text.find("{")
            if start != -1:
                end = answer_text.rfind("}") + 1
                json_str = answer_text[start:end]
            else:
                json_str = "{}"

        try:
            result = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON from answer: {json_str!r}")
            result = {}

        # ── 3. Normalise fields ────────────────────────────────────────────────
        call = str(result.get("call", "")).upper()
        if call not in {"SIGNAL", "NOISE"}:
            # Fallback: scan the answer text
            upper = answer_text.upper()
            call = "SIGNAL" if "SIGNAL" in upper else "NOISE"

        confidence = float(result.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        reasoning = str(result.get("reasoning", "No reasoning provided")).strip()

        return {
            "call":         call,
            "confidence":   confidence,
            "reasoning":    reasoning,
            "thinking":     thinking,   # empty string when mode is OFF
            "raw_response": response,
        }
    
    def infer_batch(
        self,
        master_sheet_path: str,
        dataset_root: str = "dt_out/dl_dataset",
        output_path: Optional[str] = None,
        num_samples: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Run inference on a batch of images from master sheet.
        
        Args:
            master_sheet_path: Path to master_sheet.csv
            dataset_root: Root directory for images
            output_path: Path to save results CSV
            num_samples: Limit number of samples (or None for all)
        
        Returns:
            DataFrame with inference results
        """
        
        df = pd.read_csv(master_sheet_path)
        image_cols = [c for c in df.columns if c.endswith("_image") and c.lower() != "dapi_image"]
        
        if not image_cols:
            raise ValueError("No protein image columns found")
        
        logger.info(f"Running inference on {len(df)} × {len(image_cols)} = {len(df) * len(image_cols)} pairs")
        
        results = []
        
        for idx, row in df.iterrows():
            if num_samples and idx >= num_samples:
                break
            
            cell_id = row.get("cell_id", f"cell_{idx}")
            genes = str(row.get("genes", "")).strip() if "genes" in df.columns else ""
            
            for col in image_cols:
                if pd.isna(row[col]):
                    continue
                
                img_path = Path(dataset_root) / str(row[col])
                marker_name = self._marker_from_column(col)
                
                if not img_path.exists():
                    logger.warning(f"Image not found: {img_path}")
                    continue
                
                logger.info(f"Inferring {cell_id} / {marker_name}")
                
                # Run inference
                result = self.infer_signal_noise(
                    image_path=str(img_path),
                    marker_name=marker_name,
                    genes=genes,
                    include_image=True,
                )
                
                results.append({
                    "cell_id": cell_id,
                    "marker": marker_name,
                    "image_path": str(img_path),
                    "genes": genes[:100] if genes else "",  # Truncate for CSV
                    "signal_call": result["call"],
                    "confidence": result["confidence"],
                    "reasoning": result["reasoning"],
                })
        
        results_df = pd.DataFrame(results)
        
        if output_path:
            results_df.to_csv(output_path, index=False)
            logger.info(f"Results saved to: {output_path}")
        
        return results_df
    
    @staticmethod
    def _marker_from_column(col_name: str) -> str:
        """Extract marker name from column"""
        marker = re.sub(r"^protein_", "", col_name)
        marker = re.sub(r"_image$", "", marker)
        marker = marker.replace("_", "/").upper()
        return marker


def main():
    """Example usage of inference"""
    
    # Initialize inference
    model = Gemma4QLoRAInference(
        checkpoint_dir="gemma4_qlora_checkpoints/final",
        device="cuda",
    )
    
    # Example 1: Single image inference
    logger.info("="*80)
    logger.info("Example 1: Single Image Inference")
    logger.info("="*80)
    
    result = model.infer_signal_noise(
        image_path="dt_out/dl_dataset/proteins/cd45/some_image.jpg",
        marker_name="CD45",
        genes="CD45 high; CD3E moderate; CD8A low",
        include_image=True,
    )
    
    logger.info(f"Result: {result}")
    
    # Example 2: Batch inference
    logger.info("="*80)
    logger.info("Example 2: Batch Inference")
    logger.info("="*80)
    
    results_df = model.infer_batch(
        master_sheet_path="dt_out/dl_dataset/master_sheet.csv",
        dataset_root="dt_out/dl_dataset",
        output_path="gemma4_inference_results.csv",
        num_samples=50,  # Run on first 50 samples
    )
    
    # Print summary statistics
    logger.info("\n" + "="*80)
    logger.info("Inference Summary")
    logger.info("="*80)
    logger.info(f"Total predictions: {len(results_df)}")
    logger.info(f"SIGNAL calls: {(results_df['signal_call'] == 'SIGNAL').sum()}")
    logger.info(f"NOISE calls: {(results_df['signal_call'] == 'NOISE').sum()}")
    logger.info(f"Mean confidence: {results_df['confidence'].mean():.3f}")
    logger.info(f"Median confidence: {results_df['confidence'].median():.3f}")
    
    # Confidence distribution
    logger.info(f"\nConfidence distribution:")
    for marker in results_df["marker"].unique():
        marker_results = results_df[results_df["marker"] == marker]
        sig_conf = marker_results[marker_results["signal_call"] == "SIGNAL"]["confidence"].mean()
        noise_conf = marker_results[marker_results["signal_call"] == "NOISE"]["confidence"].mean()
        logger.info(f"  {marker}: SIGNAL={sig_conf:.3f}, NOISE={noise_conf:.3f}")


if __name__ == "__main__":
    main()
