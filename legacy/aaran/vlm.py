"""VLM access for aaran — Gemma-4 (local) or Claude (Anthropic API).

Two public entry points:
  * ``run_text_image(img, prompt, system, config)`` — generic single-image call
    used by the GMM background-peak decider (Step 1).
  * ``classify_centroids(centroids_df, config)`` — SIGNAL/NOISE call per kNN
    centroid image (Step 4c).

The model is loaded once as a module-level singleton.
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
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

from .config import Config

CALLS_FILE = "centroid_calls.parquet"

_model = None
_processor = None
_anthropic_client = None


def _is_claude(config: Config) -> bool:
    return config.vlm_model.lower().startswith("claude")


_SYSTEM_PROMPT = (
    "You are an expert computational pathologist specialising in spatial proteomics "
    "and single-cell fluorescence microscopy. You decide whether antibody staining is "
    "real SIGNAL or background NOISE.\n\n"
    "KEY RULES:\n"
    "- SIGNAL = bright, spatially localised staining with a plausible subcellular "
    "pattern (membrane / cytoplasm / nucleus as expected for the marker).\n"
    "- NOISE = diffuse, dim, speckled, or morphologically implausible staining.\n"
    "- Membrane/cytoplasmic localisation is expected for CD4, CD8A, CD3E, CD45, CD20, "
    "CD11c, CD68, CD16, CD138, CD163, alphaSMA, Vimentin, E-Cadherin, PanCK, CD31.\n"
    "- Nuclear localisation is expected for Ki-67, PCNA, Beta-catenin (also membrane).\n"
    "Return only the requested JSON."
)


# ─── Local Gemma loader ──────────────────────────────────────────────────────

def _load_vlm(config: Config) -> None:
    global _model, _processor
    if _model is not None:
        return
    mid, cd = config.vlm_model, config.cache_dir
    hf_cfg = AutoConfig.from_pretrained(mid, cache_dir=cd)
    _processor = AutoProcessor.from_pretrained(mid, cache_dir=cd)
    flash_ok = importlib.util.find_spec("flash_attn") is not None
    mtype = getattr(hf_cfg, "model_type", "")
    attn = "flash_attention_2" if (flash_ok and "gemma4" not in mtype) else "sdpa"
    _model = AutoModelForCausalLM.from_pretrained(
        mid, device_map="cuda", torch_dtype="auto", cache_dir=cd,
        attn_implementation=attn,
    ).eval()
    print(f"[vlm] loaded {mid}  attn={attn}")


# ─── Anthropic loader ────────────────────────────────────────────────────────

def _load_claude(config: Config) -> None:
    global _anthropic_client
    if _anthropic_client is not None:
        return
    import anthropic
    if not config.claude_api_key:
        raise ValueError("claude_api_key required for a Claude model")
    _anthropic_client = anthropic.Anthropic(api_key=config.claude_api_key)
    print(f"[vlm] Claude client ready  model={config.vlm_model}")


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.standard_b64encode(buf.read()).decode()


# ─── Generic single-image runner ─────────────────────────────────────────────

def run_text_image(img: Image.Image, prompt: str, system: str, config: Config) -> str:
    """Run the VLM on one image + text and return the raw response string."""
    if _is_claude(config):
        _load_claude(config)
        return _run_claude_raw(img, prompt, system, config)
    _load_vlm(config)
    return _run_gemma_raw(img, prompt, system, config)


def _run_gemma_raw(img: Image.Image, prompt: str, system: str, config: Config) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ]},
    ]
    chat_text = _processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = _processor(text=[chat_text], images=[img], padding=True, return_tensors="pt")
    device = next(_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        ids = _model.generate(**inputs, max_new_tokens=config.max_new_tokens, do_sample=False)
    trimmed = ids[0][inputs["input_ids"].shape[1]:]
    return _processor.decode(trimmed, skip_special_tokens=True)


# ─── Generic multi-image runner (for RAG / few-shot prompting) ───────────────

def run_blocks(blocks: list, system: str, config: Config) -> str:
    """Run the VLM on an interleaved list of content blocks and return the raw
    response.  Each block is either ``("text", str)`` or ``("image", PIL.Image)``.

    Used for retrieval-augmented prompts that interleave labelled exemplar
    images with the query image.
    """
    if _is_claude(config):
        _load_claude(config)
        return _run_claude_blocks(blocks, system, config)
    _load_vlm(config)
    return _run_gemma_blocks(blocks, system, config)


def _run_gemma_blocks(blocks: list, system: str, config: Config) -> str:
    content = []
    images: list[Image.Image] = []
    for kind, val in blocks:
        if kind == "image":
            content.append({"type": "image", "image": val})
            images.append(val)
        else:
            content.append({"type": "text", "text": val})
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]
    chat_text = _processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = _processor(text=[chat_text], images=images, padding=True,
                        return_tensors="pt")
    device = next(_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        ids = _model.generate(**inputs, max_new_tokens=config.max_new_tokens,
                              do_sample=False)
    trimmed = ids[0][inputs["input_ids"].shape[1]:]
    return _processor.decode(trimmed, skip_special_tokens=True)


def _run_claude_blocks(blocks: list, system: str, config: Config) -> str:
    content = []
    for kind, val in blocks:
        if kind == "image":
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": _img_to_b64(val)}})
        else:
            content.append({"type": "text", "text": val})
    for attempt in range(8):
        try:
            resp = _anthropic_client.messages.create(
                model=config.vlm_model, max_tokens=config.max_new_tokens,
                system=system, messages=[{"role": "user", "content": content}])
            for block in resp.content:
                if hasattr(block, "text"):
                    return block.text
            raise RuntimeError("no text block in Claude response")
        except Exception as exc:                       # noqa: BLE001
            code = getattr(exc, "status_code", None)
            if code in (429, 529) and attempt < 7:
                wait = min(2 ** attempt, 60)
                print(f"  [vlm] transient ({code}); retry in {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def _run_claude_raw(img: Image.Image, prompt: str, system: str, config: Config) -> str:
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": _img_to_b64(img)}},
        {"type": "text", "text": prompt},
    ]
    for attempt in range(8):
        try:
            resp = _anthropic_client.messages.create(
                model=config.vlm_model, max_tokens=config.max_new_tokens,
                system=system, messages=[{"role": "user", "content": content}])
            for block in resp.content:
                if hasattr(block, "text"):
                    return block.text
            raise RuntimeError("no text block in Claude response")
        except Exception as exc:                       # noqa: BLE001
            code = getattr(exc, "status_code", None)
            if code in (429, 529) and attempt < 7:
                wait = min(2 ** attempt, 60)
                print(f"  [vlm] transient ({code}); retry in {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


# ─── False-colour compositing for centroid crops ─────────────────────────────

def _make_false_color(crop_path: str, tile: int) -> Image.Image:
    """Render the VLM image: protein=green, dapi=blue.

    Reads the unified crop written by ``segment.py`` (page0 DAPI, page1 protein,
    page2 polygon-outline mask).  This is the SAME unmasked, coordinate-based
    crop fed to SubCell, so the displayed image and the drawn outline share one
    frame — no centre mismatch.  The target cell is outlined in red.
    """
    arr = tifffile.imread(str(crop_path)).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr], axis=0)
    dapi, prot = arr[0], arr[1]
    boundary = arr[2] if arr.shape[0] >= 3 else None

    def norm_resize(a, resample=Image.BILINEAR, lo=None, hi=None):
        lo = float(a.min()) if lo is None else float(lo)
        hi = float(a.max()) if hi is None else float(hi)
        a = np.clip((a - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        return np.array(Image.fromarray((a * 255).astype(np.uint8), mode="L").resize(
            (tile, tile), resample), dtype=np.uint8)

    # Context view protein contrast: anchor black to the local background floor
    # (so diffuse tissue haze is suppressed) and white to the TARGET cell's own
    # peak (so its true staining shows even if a neighbour is brighter). This
    # matches the tight-crop appearance instead of letting a bright neighbour
    # wash the outlined cell out.  DAPI is min-max scaled so context nuclei show.
    if boundary is not None and (boundary > 0).any():
        inside = prot[boundary > 0]
        outside = prot[boundary == 0]
        lo = float(np.percentile(outside, 50)) if outside.size else float(prot.min())
        hi = float(inside.max())
        if hi <= lo:                      # degenerate (cell not brighter than bg)
            lo, hi = float(prot.min()), float(prot.max())
        g = norm_resize(prot, lo=lo, hi=hi)
    else:
        g = norm_resize(prot)
    b = norm_resize(dapi)
    rgb = np.stack([np.zeros_like(g), g, b], axis=-1).astype(np.float32)

    if boundary is not None and (boundary > 0).any():
        m = np.array(Image.fromarray((boundary > 0).astype(np.uint8) * 255, mode="L")
                     .resize((tile, tile), Image.NEAREST))
        inside_mask = m > 0
        # Dim everything OUTSIDE the target cell so the outlined cell stands out
        # while neighbouring tissue stays visible as faint context.  This stops
        # the model attributing a bright NEIGHBOUR's staining to the target cell.
        DIM = 0.30
        rgb[~inside_mask] *= DIM
        img = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")

        # Draw the target-cell outline in red so the model knows which cell to judge.
        er = np.zeros_like(inside_mask)
        er[1:-1, 1:-1] = (inside_mask[1:-1, 1:-1] & inside_mask[:-2, 1:-1]
                          & inside_mask[2:, 1:-1] & inside_mask[1:-1, :-2]
                          & inside_mask[1:-1, 2:])
        outline = inside_mask & ~er
        # thicken to a continuous 3px-wide line so it doesn't render with gaps
        thick = outline.copy()
        thick[:-1, :] |= outline[1:, :]; thick[1:, :] |= outline[:-1, :]
        thick[:, :-1] |= outline[:, 1:]; thick[:, 1:] |= outline[:, :-1]
        rgb2 = np.array(img)
        rgb2[thick] = [255, 0, 0]
        img = Image.fromarray(rgb2, mode="RGB")
    else:
        img = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")

    return img


_CLS_PROMPT = (
    "This is a cropped region from a 10x Xenium spatial proteomics slide, centred "
    "on one segmented cell. The protein channel ({channel}) is GREEN and the "
    "nucleus (DAPI) is BLUE.\n"
    "ONLY the cell outlined in RED is the TARGET. The surrounding tissue is "
    "intentionally DIMMED and is context only — bright green in neighbouring "
    "(dimmed) cells is NOT this cell's signal and must be ignored.\n"
    "This target cell represents a neighbourhood of {n} visually similar cells.\n"
    "{gene_line}\n"
    "Decide step by step: (1) Look ONLY inside the red outline. (2) Is there green "
    "{channel} staining INSIDE it, and is it clearly brighter / more localised "
    "than the immediately adjacent dimmed background? (3) If the green is only "
    "outside the outline, or the inside is as dim as the background, it is NOISE.\n"
    "SIGNAL = real localised staining INSIDE the red cell. NOISE = the outlined "
    "cell is dim/diffuse even if neighbours are bright. The RNA note is only soft "
    "context for the likely cell type; it must NOT by itself decide the call.\n"
    "Return ONLY JSON: "
    '{{"description": "<=25 words on staining INSIDE the red outline", '
    '"call": "SIGNAL" or "NOISE", "reasoning": "<=25 words"}}'
)


def _gene_line(channel: str, row) -> str:
    """Build a soft RNA *context* sentence (cell-type hint), not quantitative
    evidence, from the optional centroid columns."""
    gene = getattr(row, "gene", None)
    if not gene or (isinstance(gene, float) and pd.isna(gene)):
        return ("Context: no matching RNA probe exists for this marker in the panel.")
    frac = getattr(row, "gene_frac_pos", float("nan"))
    if pd.isna(frac):
        return (f"Context: matching gene {gene} RNA is available but not summarised "
                f"for this neighbourhood.")
    pct = 100 * float(frac)
    if pct >= 60:
        level = "most"
    elif pct >= 25:
        level = "some"
    elif pct > 0:
        level = "few"
    else:
        level = "essentially no"
    return (
        f"Context only: {level} cells in this neighbourhood transcribe the matching "
        f"gene {gene}, hinting these may {'well ' if pct >= 60 else ''}be a cell type "
        f"that {'expresses' if pct >= 25 else 'does not strongly express'} {channel}. "
        f"Use this only to set expectations, not to decide.")


# ─── RAG: RNA-anchored SIGNAL exemplars ──────────────────────────────────────

def _select_rag_exemplars(centroids_df: pd.DataFrame, config: Config) -> dict:
    """Per channel, pick the most confident true-SIGNAL exemplars using the
    *independent* RNA evidence (not the image), to use as few-shot references.

    Ranking: highest neighbourhood RNA-positive fraction, then highest medoid
    transcript count, requiring the medoid itself to express the gene
    (``>= rag_min_gene_count``).  Returns ``{channel: [exemplar_row, ...]}``.

    These exemplars are excluded from being judged against themselves.
    """
    out: dict[str, list] = {}
    if not getattr(config, "rag_enabled", False):
        return out
    if "gene_frac_pos" not in centroids_df.columns:
        return out
    for ch, grp in centroids_df.groupby("channel"):
        cand = grp[
            grp["gene_count_medoid"].fillna(0) >= config.rag_min_gene_count
        ].copy()
        if cand.empty:
            continue
        # Prefer fully RNA-positive neighbourhoods that are also LARGE (more
        # representative) and have high medoid transcript counts.  Singletons are
        # de-prioritised by ranking neighbourhood size before raw counts.
        cand = cand.sort_values(
            ["gene_frac_pos", "n_members", "gene_count_medoid"],
            ascending=False)
        exemplars = []
        for r in cand.itertuples(index=False):
            if not Path(r.crop_path).exists():
                continue
            exemplars.append(r)
            if len(exemplars) >= config.rag_n_examples:
                break
        if exemplars:
            out[ch] = exemplars
    return out


def _build_rag_blocks(channel: str, query_img: Image.Image, prompt: str,
                      exemplars: list, config: Config) -> list:
    """Interleave labelled SIGNAL exemplar images with the query image."""
    blocks: list = []
    if exemplars:
        blocks.append(("text",
            f"Here are {len(exemplars)} REFERENCE images of confirmed REAL "
            f"{channel} SIGNAL (the outlined cell transcribes the matching gene "
            f"and shows true staining). Study what genuine {channel} staining "
            f"looks like inside the red outline:"))
        for k, ex in enumerate(exemplars, 1):
            blocks.append(("text", f"REFERENCE {k} — confirmed {channel} SIGNAL:"))
            blocks.append(("image", _make_false_color(ex.crop_path, config.vlm_tile_size)))
        blocks.append(("text",
            "Now classify the QUERY cell below. Compare its inside-outline "
            "staining to the references: similar localised brightness = SIGNAL; "
            "much dimmer/diffuse = NOISE."))
    blocks.append(("text", "QUERY cell:"))
    blocks.append(("image", query_img))
    blocks.append(("text", prompt))
    return blocks


def _build_bank_blocks(channel: str, query_img: Image.Image, prompt: str,
                       picks: list, config: Config) -> list:
    """Interleave retrieved SIGNAL + NOISE reference thumbnails with the query.

    ``picks`` come from ``reference_bank.ReferenceBank.retrieve`` — each is
    ``{"label", "thumb_path", "score"}``.  Unlike static RAG, these are chosen
    per query (cosine-nearest) and include contrastive NOISE examples.
    """
    sig = [p for p in picks if p["label"] == "SIGNAL"]
    noise = [p for p in picks if p["label"] == "NOISE"]
    blocks: list = []
    if sig:
        blocks.append(("text",
            f"REFERENCE images of confirmed REAL {channel} SIGNAL (localised "
            f"staining inside the red outline):"))
        for p in sig:
            blocks.append(("image", Image.open(p["thumb_path"]).convert("RGB")))
    if noise:
        blocks.append(("text",
            f"REFERENCE images of confirmed {channel} NOISE (bright-looking but "
            f"NOT real staining — diffuse/background inside the outline):"))
        for p in noise:
            blocks.append(("image", Image.open(p["thumb_path"]).convert("RGB")))
    if sig or noise:
        blocks.append(("text",
            "Now classify the QUERY cell. Compare its inside-outline staining to "
            "BOTH reference sets: closer to the SIGNAL refs = SIGNAL; closer to "
            "the NOISE refs = NOISE."))
    blocks.append(("text", "QUERY cell:"))
    blocks.append(("image", query_img))
    blocks.append(("text", prompt))
    return blocks


def _parse(raw: str) -> dict:
    obj: dict = {}
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = {}
    call = str(obj.get("call", "")).upper()
    if call not in {"SIGNAL", "NOISE"}:
        call = "SIGNAL" if "SIGNAL" in raw.upper() else "NOISE"
    return {
        "description": str(obj.get("description", "")).strip(),
        "call": call,
        "reasoning": str(obj.get("reasoning", "")).strip() or raw[:200],
    }


def classify_centroids(centroids_df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Classify each kNN centroid crop as SIGNAL or NOISE."""
    out_path = config.out(CALLS_FILE)
    if out_path.exists():
        print(f"[vlm] {out_path} exists — loading.")
        return pd.read_parquet(out_path)

    if _is_claude(config):
        _load_claude(config)
    else:
        _load_vlm(config)

    mode = getattr(config, "rag_mode", "static")

    # ── reference_bank mode: pre-load bank + embed query medoids once ────────
    bank = None
    query_vecs: dict = {}
    if getattr(config, "rag_enabled", False) and mode == "reference_bank":
        from .reference_bank import load_bank, embed_crops_for_bank
        bank = load_bank(config)
        print(f"[vlm] reference-bank RAG — {bank.manifest.get('n_exemplars', '?')} "
              f"exemplars, embedder={bank.embedder_id}")
        paths = [r.crop_path for r in centroids_df.itertuples(index=False)
                 if Path(r.crop_path).exists()]
        vecs = embed_crops_for_bank(paths, config)
        query_vecs = {p: v for p, v in zip(paths, vecs)}

    # ── static mode: per-channel RNA-anchored SIGNAL exemplars ───────────────
    rag = {} if mode == "reference_bank" else _select_rag_exemplars(centroids_df, config)
    rag_ids = {(ex.channel, ex.centroid_id) for exs in rag.values() for ex in exs}
    if rag:
        n = {ch: len(v) for ch, v in rag.items()}
        print(f"[vlm] static RAG — SIGNAL exemplars per channel: {n}")

    records: list[dict] = []
    for row in tqdm(centroids_df.itertuples(index=False), total=len(centroids_df), desc="[vlm]"):
        if not Path(row.crop_path).exists():
            records.append({"channel": row.channel, "centroid_id": row.centroid_id,
                            "description": "", "call": "NOISE",
                            "reasoning": "missing crop"})
            continue

        # ── Probe Gate: early exit for high-confidence Probe calls ─────
        p_noise = getattr(row, "p_noise", None)
        if p_noise is not None:
            if p_noise >= config.probe_noise_thresh:
                records.append({
                    "channel": row.channel, "centroid_id": row.centroid_id,
                    "description": "Probe-gated NOISE", "call": "NOISE",
                    "reasoning": f"Linear probe p(NOISE)={p_noise:.3f} >= {config.probe_noise_thresh}"
                })
                continue
            if p_noise <= config.probe_signal_thresh:
                records.append({
                    "channel": row.channel, "centroid_id": row.centroid_id,
                    "description": "Probe-gated SIGNAL", "call": "SIGNAL",
                    "reasoning": f"Linear probe p(NOISE)={p_noise:.3f} <= {config.probe_signal_thresh}"
                })
                continue

        img = _make_false_color(row.crop_path, config.vlm_tile_size)
        prompt = _CLS_PROMPT.format(channel=row.channel, n=int(row.n_members),
                                    gene_line=_gene_line(row.channel, row))
        # An exemplar is itself a confirmed SIGNAL — don't re-judge it (static only).
        if (row.channel, row.centroid_id) in rag_ids:
            parsed = {"description": "RNA-anchored SIGNAL exemplar",
                      "call": "SIGNAL",
                      "reasoning": "high matching-RNA reference cell"}
        elif bank is not None:
            # reference_bank: cosine-retrieve nearest SIGNAL + NOISE thumbnails.
            try:
                qv = query_vecs.get(row.crop_path)
                picks = (bank.retrieve(qv, row.channel, config.bank_k_signal,
                                       config.bank_k_noise) if qv is not None else [])
                if picks:
                    blocks = _build_bank_blocks(row.channel, img, prompt, picks, config)
                    raw = run_blocks(blocks, _SYSTEM_PROMPT, config)
                else:
                    raw = run_text_image(img, prompt, _SYSTEM_PROMPT, config)
                parsed = _parse(raw)
            except Exception as exc:                   # noqa: BLE001
                print(f"  [vlm] error {row.channel}/{row.centroid_id}: {exc}")
                parsed = {"description": "", "call": "NOISE", "reasoning": str(exc)[:200]}
        else:
            exemplars = [ex for ex in rag.get(row.channel, [])
                         if (ex.channel, ex.centroid_id) != (row.channel, row.centroid_id)]
            try:
                if exemplars:
                    blocks = _build_rag_blocks(row.channel, img, prompt, exemplars, config)
                    raw = run_blocks(blocks, _SYSTEM_PROMPT, config)
                else:
                    raw = run_text_image(img, prompt, _SYSTEM_PROMPT, config)
                parsed = _parse(raw)
            except Exception as exc:                   # noqa: BLE001
                print(f"  [vlm] error {row.channel}/{row.centroid_id}: {exc}")
                parsed = {"description": "", "call": "NOISE", "reasoning": str(exc)[:200]}
        rec = {"channel": row.channel, "centroid_id": row.centroid_id, **parsed}
        rec["rag_exemplar"] = (row.channel, row.centroid_id) in rag_ids
        # carry evidence into the output for the report / auditing
        for col in ("gene", "gene_count_medoid", "gene_frac_pos", "gene_mean", "p_noise"):
            if hasattr(row, col):
                rec[col] = getattr(row, col)
        records.append(rec)

    calls = pd.DataFrame(records)
    calls.to_parquet(out_path, index=False)
    print(f"[vlm] saved {len(calls)} centroid calls -> {out_path}")
    return calls
