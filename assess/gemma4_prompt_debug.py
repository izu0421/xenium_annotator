"""Debug Gemma4 zero-shot stain calls: test prompt/input variants vs manual labels.

Earlier full run failed two ways:
  1. stale in-process code -> every row parsed to NOISE/0.5/"No reasoning provided"
  2. deeper: Gemma calls the triptych montage "synthetic digital artifacts"
     (conf 1.0) — it does not recognise the 3-panel figure as microscopy.

This script evaluates 3 variants on N manually-labelled crops (balanced
signal/noise) and reports accuracy per variant:

  A. triptych + old prompt              (reproduce failure)
  B. triptych + explicit layout prompt  (explain the montage; calibrate)
  C. single protein panel + calibrated prompt

Usage:
  /home/yzy21/micromamba/envs/gemma/bin/python gemma4_prompt_debug.py --n 12 --gpu 0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ANNOT = HERE / "annotations"


def load_z():
    spec = importlib.util.spec_from_file_location(
        "z", HERE / "gemma4_zero_shot_autolabel.py")
    z = importlib.util.module_from_spec(spec)
    saved_argv = sys.argv
    sys.argv = ["z"]
    spec.loader.exec_module(z)
    sys.argv = saved_argv
    return z


PROMPT_OLD = """Analyze this {marker} immunofluorescence image from 10x Xenium spatial proteomics.

Classify the signal. Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of image evidence"
}}"""

PROMPT_LAYOUT = """You are looking at a scientific figure showing ONE cell from a 10x Xenium spatial proteomics experiment. It is a montage of three microscopy panels of the SAME cell, side by side:
- LEFT panel: DAPI nuclear stain (grayscale). The nucleus appears as a bright blob.
- MIDDLE panel: {marker} protein immunofluorescence, contrast-scaled per-image (orange/yellow colormap). Faint or grainy appearance is NORMAL for this data.
- RIGHT panel: the same {marker} protein signal on a global intensity scale (dark = weak staining overall).
A cyan outline marks the segmented cell boundary in each panel.

This IS real microscopy data at high magnification (a single cell, ~10 micrometres). Low resolution, graininess, and blockiness are expected; do NOT call it synthetic or corrupted.

Question: does the {marker} staining in this cell look like genuine membrane/cell-associated SIGNAL, or like nonspecific background/artefact NOISE?
Judge by: signal concentrated at or within the cyan cell boundary (SIGNAL) vs diffuse speckle everywhere / bright patches unrelated to the cell (NOISE).

Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of image evidence"
}}"""

PROMPT_SINGLE = """This is a single-channel immunofluorescence microscopy image of ONE cell (~10 micrometres) from a 10x Xenium experiment, showing {marker} protein staining. Brighter = more staining. Graininess and low resolution are normal at this scale — this is real microscopy, not a synthetic image.

Question: does the staining look like genuine cell-associated SIGNAL (bright region shaped like / overlapping a cell) or nonspecific background NOISE (uniform speckle, or bright junk unrelated to any cell shape)?

Return ONLY valid JSON:
{{
  "call": "SIGNAL" or "NOISE",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of image evidence"
}}"""


def protein_panel_image(crop_path: str, out_path: Path, lo: float, hi: float) -> Path:
    """Render the protein channel alone (local-scaled, magma) as a PNG."""
    import tifffile
    from matplotlib import cm

    arr = tifffile.imread(crop_path)
    prot = np.asarray(arr[1], dtype=np.float32)
    p1, p99 = np.percentile(prot, [1, 99])
    if p99 <= p1:
        p99 = p1 + 1e-6
    x = np.clip((prot - p1) / (p99 - p1), 0, 1)
    try:
        cmap = cm.colormaps["magma"]
    except Exception:
        cmap = cm.get_cmap("magma")
    rgb = (cmap(x)[..., :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgb).resize((448, 448), Image.NEAREST)
    img.save(out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="samples per class")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)

    z = load_z()

    man = pd.read_csv(ANNOT / "annotations_final.csv")
    man = man[man["label"].isin(["signal", "noise"])]
    sig = man[man["label"] == "signal"].sample(args.n, random_state=0)
    noi = man[man["label"] == "noise"].sample(args.n, random_state=0)
    test = pd.concat([sig, noi]).reset_index(drop=True)
    print(f"test set: {len(test)} crops ({args.n} signal / {args.n} noise)")

    model, processor, tokenizer = z.load_zeroshot_model(
        model_id="google/gemma-4-31b-it",
        cache_dir="/home/yzy21/yy/huggingface",
        use_flash_attn=False,
        allow_network=False,
    )
    device = next(model.parameters()).device

    def ask(image_path: str, prompt: str) -> dict:
        image = Image.open(image_path).convert("RGB")
        messages = [
            {"role": "system", "content": (
                "You are an expert microscopist. Answer precisely and return only the requested JSON.")},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
        ]
        chat_text = z._apply_chat_template_with_thinking(processor, messages, False)
        inputs = processor(text=[chat_text], images=[image], padding=True, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        raw = processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return z.parse_zero_shot_response(raw)

    trip_dir = ANNOT / "triptych_cache"
    panel_dir = ANNOT / "panel_cache"
    panel_dir.mkdir(exist_ok=True)
    lo, hi = 0.0, 1.0  # single-panel uses local scaling only

    variants = {
        "A_triptych_old": None,
        "B_triptych_layout": None,
        "C_single_panel": None,
    }
    rows = []
    for _, r in test.iterrows():
        sid = int(r["sample_id"])
        marker = str(r["channel"])
        trip = trip_dir / f"{sid:06d}.png"
        if not trip.exists():
            print(f"skip {sid}: no cached triptych")
            continue
        panel = protein_panel_image(str(r["crop_path"]), panel_dir / f"{sid:06d}.png", lo, hi)

        for variant, (img_path, prompt) in {
            "A_triptych_old": (trip, PROMPT_OLD.format(marker=marker)),
            "B_triptych_layout": (trip, PROMPT_LAYOUT.format(marker=marker)),
            "C_single_panel": (panel, PROMPT_SINGLE.format(marker=marker)),
        }.items():
            try:
                out = ask(str(img_path), prompt)
                call, conf, reason = out["call"], out["confidence"], out["reasoning"]
                if reason == "No reasoning provided":
                    print(f"    RAW: {out.get('raw_response', '')[:200]!r}", flush=True)
            except Exception as e:
                call, conf, reason = "ERROR", 0.0, str(e)[:120]
            rows.append({
                "sample_id": sid, "channel": marker, "truth": r["label"].upper(),
                "variant": variant, "call": call, "confidence": conf,
                "reasoning": reason[:160],
            })
            print(f"[{sid} {marker} truth={r['label']:6s}] {variant}: "
                  f"{call} ({conf:.2f}) — {reason[:80]}", flush=True)

    df = pd.DataFrame(rows)
    out_csv = ANNOT / "gemma4_prompt_debug.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nsaved -> {out_csv}\n")

    for variant, g in df.groupby("variant"):
        ok = g[g["call"].isin(["SIGNAL", "NOISE"])]
        acc = (ok["call"] == ok["truth"]).mean() if len(ok) else float("nan")
        n_sig = (ok["call"] == "SIGNAL").sum()
        print(f"{variant:20s} acc={acc:.2f} (n={len(ok)}, SIGNAL calls={n_sig})")


if __name__ == "__main__":
    main()
