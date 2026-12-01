"""Step 3b – Classify each (channel, cluster) as SIGNAL or NOISE using Gemma-4.

Each cluster is represented by N images of the *center cell* plus the
detected gene-expression profile for each of those cells.

The VLM is loaded once as a module-level singleton.

Output: <out_dir>/cluster_calls.parquet
    channel | cluster_id | call | reasoning
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from .config import Config

CALLS_FILE = "cluster_calls.parquet"

# ─── Module-level VLM singleton ──────────────────────────────────────────────
_model: AutoModelForCausalLM | None = None
_processor: AutoProcessor | None = None
_vision_enabled: bool = False

# ─── Anthropic singleton ──────────────────────────────────────────────────────
_anthropic_client = None


def _is_claude(config: Config) -> bool:
    return config.vlm_model.lower().startswith("claude")


# ─── Shared system prompt ─────────────────────────────────────────────────────
_SYSTEM_PROMPT = (
    "You are an expert computational pathologist specialising in spatial proteomics "
    "and single-cell fluorescence microscopy.\n"
    "You carefully examine both fluorescence microscopy images and gene expression data "
    "before making a call.\n\n"
    "KEY BIOLOGICAL RULES you must apply:\n"
    "- CD4 and CD8A/CD8B are MUTUALLY EXCLUSIVE: a T cell is either CD4+ (helper) or "
    "CD8+ (cytotoxic), never both. If the stained channel is CD4 but the detected genes "
    "include CD8A/CD8B (or vice versa), treat the staining as NOISE.\n"
    "- CD3E, CD3D, CD3G are pan-T-cell markers and are compatible with BOTH CD4 and CD8 "
    "protein staining.\n"
    "- Membrane/cytoplasmic localisation is expected for CD4, CD8, CD3, CD45, CD20, "
    "CD11b, CD11c, PDPN, SMA (ACTA2). Nuclear staining for these is implausible → NOISE.\n"
    "- Nuclear localisation is expected for SOX10, PAX8, TTF1, NKX2-1, Ki67/MKI67.\n"
    "- aSMA (ACTA2 / ALPHASMA) marks smooth muscle / myofibroblasts; it should show "
    "stress-fibre cytoplasmic staining, not diffuse dim signal.\n\n"
    "Return only the requested JSON."
)


# ─── Claude loader & runner ───────────────────────────────────────────────────

def _load_claude(config: Config) -> None:
    global _anthropic_client
    if _anthropic_client is not None:
        return
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "anthropic package not installed. Run: pip install anthropic"
        ) from exc
    if not config.claude_api_key:
        raise ValueError(
            "claude_api_key must be set in Config (or --claude-api-key on CLI) "
            "when using a Claude model."
        )
    _anthropic_client = anthropic.Anthropic(api_key=config.claude_api_key)
    print(f"[vlm] Claude client ready  model={config.vlm_model}")


def _img_to_b64(img: Image.Image) -> str:
    """Encode a PIL Image to a PNG base64 string for the Anthropic API."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.standard_b64encode(buf.read()).decode()


def _run_claude(
    image_paths: list[str],
    genes_per_rep: list[str],
    channel: str,
    n_cells: int,
    config: Config,
    dapi_map: dict[str, Path] | None = None,
) -> str:
    """Call the Anthropic Messages API with vision and return raw text."""
    if not image_paths:
        raise ValueError("image_paths list is empty")
    
    tile = config.vlm_tile_size
    img = _make_false_color(image_paths[0], _dapi_for_path(image_paths[0], dapi_map or {}), tile)
    center_genes = genes_per_rep[0] if genes_per_rep else "none detected"

    content: list[dict] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": _img_to_b64(img),
            },
        },
        {"type": "text", "text": f"Detected genes for the CENTER cell: {center_genes}\n"},
    ]

    prompt_text = (
        f"You are an expert computational pathologist reviewing a fluorescence microscopy "
        f"image from a 10x Xenium spatial proteomics experiment.\n\n"
        f"The image shows a single cell crop with a 3×3 grid overlay. "
        f"This cell is representative of a cluster of {n_cells} cells with similar {channel} staining. "
        "Protein channel is shown in GREEN; nucleus (DAPI) is shown in BLUE.\n\n"
        "The CENTER square of the 3×3 grid contains the cell to evaluate. "
        "The surrounding 8 squares show neighbouring tissue context.\n\n"
        "STEP 1 — Describe the CENTER cell (relative to the grid): Before making any "
        "classification, describe what you observe in the center square — staining "
        "intensity compared to neighbours, spatial localisation (nuclear / cytoplasmic / "
        "membranous / diffuse), and any distinctive morphological features.\n\n"
        "STEP 2 — Classify: Based on your description and the provided gene expression, decide:\n"
        "  * SIGNAL: real, specific protein expression — bright, spatially localised "
        "staining with a plausible subcellular pattern and/or supporting detected genes\n"
        "  * NOISE: background / non-specific — diffuse, or morphologically "
        "implausible staining with no supporting gene expression\n\n"
        "Return ONLY valid JSON (no other text):\n"
        '{"description": "<=30 words on CENTER cell appearance relative to the grid", '
        '"call": "SIGNAL" or "NOISE", '
        '"reasoning": "<=30 words citing staining pattern AND relevant genes"}'
    )
    content.append({"type": "text", "text": prompt_text})

    # Small baseline delay to avoid bursting the API (common trigger for
    # the spurious 400 "credit balance too low" transient error).
    time.sleep(0.5)

    for attempt in range(10):
        try:
            response = _anthropic_client.messages.create(
                model=config.vlm_model,
                max_tokens=config.max_new_tokens,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
            # Check if response has content before accessing
            if not response.content or len(response.content) == 0:
                raise RuntimeError(f"Empty response.content from Claude API (attempt {attempt+1}/10)")
            
            # Claude models with extended thinking (e.g., claude-fable-5) return multiple blocks:
            # ThinkingBlock (no .text) + TextBlock (has .text). Find the first TextBlock.
            for block in response.content:
                if hasattr(block, 'text'):
                    return block.text
            
            # Fallback if no text block found
            raise RuntimeError(f"No TextBlock found in response.content (got {[type(b).__name__ for b in response.content]})")
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            msg  = str(exc).lower()
            # 529 = API overloaded.
            # 400 "credit balance too low" is a spurious transient billing-system
            # error that appears under burst load despite having credits.
            is_billing = code == 400 and "credit balance is too low" in msg
            is_overload = code == 529
            is_empty_response = "empty response.content" in msg
            if ((is_billing or is_overload or is_empty_response) and attempt < 9):
                # Billing errors need a longer back-off than overload errors.
                wait = (15 * (2 ** attempt)) if is_billing else (2 ** attempt)
                wait = min(wait, 120)  # cap at 2 minutes
                print(f"  [vlm] transient error (attempt {attempt+1}/10): {exc}, "
                      f"retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


# ─── HF loader ────────────────────────────────────────────────────────────────

def _load_vlm(config: Config) -> None:
    global _model, _processor, _vision_enabled
    if _model is not None:
        return

    mid = config.vlm_model
    cd = config.cache_dir

    hf_cfg = AutoConfig.from_pretrained(mid, cache_dir=cd)
    _processor = AutoProcessor.from_pretrained(mid, cache_dir=cd)

    flash_ok = importlib.util.find_spec("flash_attn") is not None
    mtype = getattr(hf_cfg, "model_type", "")
    # Gemma-4 has head_dim > 256 in some layers; FlashAttention only supports <=256
    attn = "flash_attention_2" if (flash_ok and "gemma4" not in mtype) else "sdpa"

    _model = AutoModelForCausalLM.from_pretrained(
        mid,
        device_map="cuda",
        torch_dtype="auto",
        cache_dir=cd,
        attn_implementation=attn,
    ).eval()
    _vision_enabled = hasattr(_processor, "image_processor")
    print(f"[vlm] loaded {mid}  vision={_vision_enabled}  attn={attn}")


# ─── Inference ───────────────────────────────────────────────────────────────

def _run(
    image_paths: list[str],
    genes_per_rep: list[str],
    channel: str,
    n_cells: int,
    config: Config,
    dapi_map: dict[str, Path] | None = None,
) -> str:
    """Run the VLM on a 3×3 grid of false-colour representative images and return raw text."""
    tile = config.vlm_tile_size
    img = _make_false_color(image_paths[0], _dapi_for_path(image_paths[0], dapi_map or {}), tile)
    center_genes = genes_per_rep[0] if genes_per_rep else "none detected"

    user_content: list[dict] = [
        {"type": "image", "image": img},
        {
            "type": "text",
            "text": f"Detected genes for the CENTER cell: {center_genes}\n",
        },
    ]

    prompt_text = (
        f"You are an expert computational pathologist reviewing a fluorescence microscopy "
        f"image from a 10x Xenium spatial proteomics experiment.\n\n"
        f"The image shows a single cell crop with a 3×3 grid overlay. "
        f"This cell is representative of a cluster of {n_cells} cells with similar {channel} staining. "
        "Protein channel is shown in GREEN; nucleus (DAPI) is shown in BLUE.\n\n"
        "The CENTER square of the 3×3 grid contains the cell to evaluate. "
        "The surrounding 8 squares show neighbouring tissue context.\n\n"
        "STEP 1 — Describe the CENTER cell (relative to the grid): Before making any "
        "classification, describe what you observe in the center square — staining "
        "intensity compared to neighbours, spatial localisation (nuclear / cytoplasmic / "
        "membranous / diffuse), and any distinctive morphological features.\n\n"
        "STEP 2 — Classify: Based on your description and the provided gene expression, decide:\n"
        "  * SIGNAL: real, specific protein expression — bright, spatially localised "
        "staining with a plausible subcellular pattern and/or supporting detected genes\n"
        "  * NOISE: background / non-specific — diffuse, or morphologically "
        "implausible staining with no supporting gene expression\n\n"
        "Return ONLY valid JSON (no other text):\n"
        '{"description": "<=30 words on CENTER cell appearance relative to the grid", '
        '"call": "SIGNAL" or "NOISE", '
        '"reasoning": "<=30 words citing staining pattern AND relevant genes"}'
    )
    user_content.append({"type": "text", "text": prompt_text})

    messages = [
        {
            "role": "system",
            "content": _SYSTEM_PROMPT,
        },
        {"role": "user", "content": user_content},
    ]

    chat_text = _processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _processor(
        text=[chat_text], images=[img], padding=True, return_tensors="pt"
    )
    device = next(_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        ids = _model.generate(
            **inputs, max_new_tokens=config.max_new_tokens, do_sample=False
        )
    trimmed = ids[0][inputs["input_ids"].shape[1]:]
    return _processor.decode(trimmed, skip_special_tokens=True)


# ─── Parsing ─────────────────────────────────────────────────────────────────

def _parse(raw: str) -> dict:
    """Extract call and reasoning from raw model output."""
    obj: dict = {}

    # 1. Try fenced JSON block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
        except Exception:
            pass

    # 2. Scan backwards for the last valid JSON object
    if not obj:
        end = raw.rfind("}")
        start = raw.rfind("{", 0, end + 1) if end != -1 else -1
        if start != -1:
            try:
                obj = json.loads(raw[start: end + 1])
            except Exception:
                pass

    call = str(obj.get("call", "")).upper()
    if call not in {"SIGNAL", "NOISE"}:
        call = "SIGNAL" if "SIGNAL" in raw.upper() else "NOISE"

    description = str(obj.get("description", "")).strip()
    reasoning = str(obj.get("reasoning", "")).strip() or raw[:200]
    return {"description": description, "call": call, "reasoning": reasoning}


# ─── Gene-expression helpers ──────────────────────────────────────────────────

def _load_genes_map(master_sheet: Path) -> dict[str, str]:
    """Return {cell_id: genes_string} from the master_sheet CSV."""
    df = pd.read_csv(master_sheet, usecols=["cell_id", "genes"])
    df["genes"] = df["genes"].fillna("").astype(str)
    return dict(zip(df["cell_id"], df["genes"]))


def _genes_for_path(rep_path: str, genes_map: dict[str, str]) -> str:
    """Extract cell_id from path stem and look up its gene list."""
    cell_id = Path(rep_path).stem           # e.g. "aaaaaglh-1"
    raw = genes_map.get(cell_id, "")
    if not raw:
        return "none detected"
    return raw.replace(";", ", ")


# ─── DAPI helpers ─────────────────────────────────────────────────────────────

def _load_dapi_map(master_sheet: Path, dataset_root: Path) -> dict[str, Path]:
    """Return {cell_id: absolute_dapi_path} from the master_sheet CSV."""
    df = pd.read_csv(master_sheet, usecols=["cell_id", "dapi_image"])
    result: dict[str, Path] = {}
    for _, row in df.iterrows():
        raw = row.get("dapi_image", "")
        if raw and not pd.isna(raw):
            p = Path(str(raw))
            if not p.is_absolute():
                p = Path(dataset_root) / p
            result[str(row["cell_id"])] = p
    return result


def _dapi_for_path(rep_path: str, dapi_map: dict[str, Path]) -> Path | None:
    """Extract cell_id from path stem and look up its DAPI path."""
    cell_id = Path(rep_path).stem
    return dapi_map.get(cell_id)


# ─── Image compositing helpers ────────────────────────────────────────────────

def _make_false_color(protein_path: str, dapi_path: Path | None, tile_size: int) -> Image.Image:
    """Build a false-colour RGB image with a 3×3 grid overlay.
    Protein → green, DAPI → blue.  Grid lines help the VLM locate the center cell.
    """
    def _load(p) -> np.ndarray:
        arr = tifffile.imread(str(p)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo + 1e-8)

    def _resize(a: np.ndarray) -> np.ndarray:
        return np.array(
            Image.fromarray((a * 255).astype(np.uint8), mode="L").resize(
                (tile_size, tile_size), Image.BILINEAR
            ),
            dtype=np.uint8,
        )

    prot = _resize(_load(protein_path))
    dapi = _resize(_load(dapi_path)) if (dapi_path and Path(dapi_path).exists()) else np.zeros_like(prot)
    rgb = np.stack([np.zeros_like(prot), prot, dapi], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")

    # Draw 3×3 dotted grid lines (white)
    draw = ImageDraw.Draw(img)
    t = tile_size
    dash, gap = 4, 4
    for pos in (t // 3, 2 * t // 3):
        for start in range(0, t, dash + gap):
            end = min(start + dash, t)
            draw.line([(start, pos), (end, pos)], fill=(255, 255, 255), width=1)
            draw.line([(pos, start), (pos, end)], fill=(255, 255, 255), width=1)
    return img


# ─── Main entry point ─────────────────────────────────────────────────────────

def classify_all_clusters(reps_df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Run Gemma-4 once per (channel, cluster) using representative images + genes.

    HDBSCAN noise clusters (is_noise_cluster=True) are defaulted to NOISE
    without VLM inference.

    Saves to <out_dir>/cluster_calls.parquet and returns the DataFrame.
    """
    out_path = config.out(CALLS_FILE)
    if out_path.exists():
        print(f"[vlm] {out_path} exists — loading.")
        return pd.read_parquet(out_path)

    if _is_claude(config):
        _load_claude(config)
    else:
        _load_vlm(config)

    # Build cell_id -> genes and cell_id -> dapi_path lookups from master_sheet
    genes_map = _load_genes_map(config.master_sheet)
    dapi_map = _load_dapi_map(config.master_sheet, config.dataset_root)

    records: list[dict] = []
    for _, row in tqdm(reps_df.iterrows(), total=len(reps_df), desc="[vlm]"):
        channel = str(row["channel"])
        cluster_id = int(row["cluster_id"])
        n_cells = int(row["n_cells"])
        is_noise_cluster = bool(row.get("is_noise_cluster", False))
        rep_paths: list[str] = json.loads(row["rep_paths"])
        rep_paths = [p for p in rep_paths if Path(p).exists()]

        if not rep_paths:
            records.append({
                "channel": channel,
                "cluster_id": cluster_id,
                "description": "",
                "call": "NOISE",
                "reasoning": "no representative images available",
            })
            continue

        # HDBSCAN noise clusters are called NOISE without VLM inference
        if is_noise_cluster:
            records.append({
                "channel": channel,
                "cluster_id": cluster_id,
                "description": "",
                "call": "NOISE",
                "reasoning": "HDBSCAN noise cluster — defaulted to NOISE",
            })
            continue

        genes_per_rep = [_genes_for_path(p, genes_map) for p in rep_paths]

        try:
            runner = _run_claude if _is_claude(config) else _run
            raw = runner(rep_paths, genes_per_rep, channel, n_cells, config, dapi_map)
            parsed = _parse(raw)
        except Exception as exc:
            print(f"  [vlm] error on {channel} cluster {cluster_id}: {exc}")
            parsed = {"description": "", "call": "NOISE", "reasoning": str(exc)[:200]}

        records.append({"channel": channel, "cluster_id": cluster_id, **parsed})

    calls_df = pd.DataFrame(records)
    calls_df.to_parquet(out_path, index=False)
    print(f"[vlm] saved {len(calls_df)} cluster calls -> {out_path}")
    return calls_df


# ─── Smoke-test comparison ────────────────────────────────────────────────────

def smoke_compare(
    reps_df: pd.DataFrame,
    gemma_config: Config,
    claude_config: Config,
    n: int = 3,
    claude_only: bool = False,
) -> pd.DataFrame:
    """Run Gemma and Claude on the **same** N clusters and print a side-by-side comparison.

    Loads Gemma onto the GPU and the Anthropic client in the same process.
    Returns a DataFrame with both models' description, call, and reasoning.
    If claude_only=True, skip loading/running Gemma to save GPU memory.
    """
    if not claude_only:
        _load_vlm(gemma_config)
    _load_claude(claude_config)

    genes_map = _load_genes_map(gemma_config.master_sheet)
    dapi_map  = _load_dapi_map(gemma_config.master_sheet, gemma_config.dataset_root)

    # Pick non-noise clusters only
    mask = ~reps_df.get("is_noise_cluster", pd.Series(False, index=reps_df.index)).astype(bool)
    subset = reps_df[mask].head(n)

    records: list[dict] = []
    for _, row in subset.iterrows():
        channel    = str(row["channel"])
        cluster_id = int(row["cluster_id"])
        n_cells    = int(row["n_cells"])
        rep_paths  = [p for p in json.loads(row["rep_paths"]) if Path(p).exists()]

        if not rep_paths:
            print(f"\n[smoke] {channel} cluster {cluster_id}: no images — skipping")
            continue

        genes_per_rep = [_genes_for_path(p, genes_map) for p in rep_paths]

        print(f"\n{'=' * 70}")
        print(f"  Channel: {channel}  |  Cluster: {cluster_id}  |  Cells: {n_cells}")
        print(f"  Genes (center rep): {genes_per_rep[0]}")
        print(f"{'=' * 70}")

        # ── Gemma ──────────────────────────────────────────────────────────
        if not claude_only:
            try:
                raw_gemma = _run(rep_paths, genes_per_rep, channel, n_cells, gemma_config, dapi_map)
                pg = _parse(raw_gemma)
            except Exception as exc:
                pg = {"description": "", "call": "ERROR", "reasoning": str(exc)[:200]}
        else:
            pg = {"description": "skipped", "call": "SKIPPED", "reasoning": "Claude-only mode"}

        # ── Claude ─────────────────────────────────────────────────────────
        try:
            raw_claude = _run_claude(rep_paths, genes_per_rep, channel, n_cells, claude_config, dapi_map)
            pc = _parse(raw_claude)
        except Exception as exc:
            pc = {"description": "", "call": "ERROR", "reasoning": str(exc)[:200]}

        if not claude_only:
            print(f"  GEMMA  [{pg['call']:6s}]")
            print(f"    Description : {pg.get('description', '')}")
            print(f"    Reasoning   : {pg.get('reasoning', '')}")
        print(f"  CLAUDE [{pc['call']:6s}]")
        print(f"    Description : {pc.get('description', '')}")
        print(f"    Reasoning   : {pc.get('reasoning', '')}")

        records.append({
            "channel":            channel,
            "cluster_id":         cluster_id,
            "n_cells":            n_cells,
            "genes":              genes_per_rep[0],
            "gemma_description":  pg.get("description", ""),
            "gemma_call":         pg["call"],
            "gemma_reasoning":    pg.get("reasoning", ""),
            "claude_description": pc.get("description", ""),
            "claude_call":        pc["call"],
            "claude_reasoning":   pc.get("reasoning", ""),
        })

    cmp_df = pd.DataFrame(records)
    out_path = gemma_config.out("smoke_compare.parquet")
    cmp_df.to_parquet(out_path, index=False)
    print(f"\n[smoke] comparison saved -> {out_path}")
    return cmp_df
