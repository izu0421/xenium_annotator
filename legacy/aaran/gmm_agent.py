"""Gemma background-peak decider for the GMM pre-filter (Step 1).

Provides a ``bg_decider`` callable for ``aaran.gmm.run_gmm_prefilter`` that asks
the VLM which GMM component(s) are strictly background.  The model is shown the
rendered histogram image plus a numeric summary of the fitted components and
returns the background component indices as JSON.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from .config import Config
from . import vlm as _vlm

_SYSTEM_PROMPT = (
    "You are an expert in fluorescence-microscopy signal processing for spatial "
    "proteomics. Antibody-stain intensity distributions are a mixture of a large, "
    "low-intensity BACKGROUND population (autofluorescence / non-specific binding) "
    "and one or more higher-intensity SIGNAL populations (true staining).\n"
    "Given a Gaussian-mixture decomposition of one protein's per-cell intensities, "
    "identify which component(s) are strictly background. Background is typically the "
    "lowest-mean component and usually carries the largest weight. Return only JSON."
)


def _build_prompt(channel: str, summary: list[dict]) -> str:
    comp_lines = "\n".join(
        f"  component {c['idx']}: mean={c['mean']:.3f}, std={c['std']:.3f}, "
        f"weight={c['weight']:.3f}"
        for c in summary
    )
    idxs = [c["idx"] for c in summary]
    return (
        f"Protein: {channel}\n"
        f"The histogram shows the per-cell log1p intensity distribution with the "
        f"fitted Gaussian components overlaid.\n"
        f"Fitted components (sorted by mean):\n{comp_lines}\n\n"
        f"Which component index/indices are strictly BACKGROUND?\n"
        f"Valid indices: {idxs}.\n"
        'Return ONLY JSON: {"background": [<indices>], "reasoning": "<=25 words"}'
    )


def _parse(raw: str, valid: list[int]) -> list[int]:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            bg = [int(i) for i in obj.get("background", []) if int(i) in valid]
            if bg:
                return bg
        except Exception:
            pass
    # fallback: lowest-mean component
    return [valid[0]] if valid else []


def make_gemma_bg_decider(config: Config):
    """Return a ``bg_decider(channel, summary, hist_path) -> list[int]`` closure."""
    is_claude = config.vlm_model.lower().startswith("claude")
    if is_claude:
        _vlm._load_claude(config)
    else:
        _vlm._load_vlm(config)

    def decide(channel: str, summary: list[dict], hist_path: Path) -> list[int]:
        if not summary:
            return []
        valid = [c["idx"] for c in summary]
        if len(summary) == 1:
            return valid                     # single component = all background
        prompt = _build_prompt(channel, summary)
        img = Image.open(hist_path).convert("RGB")
        try:
            raw = _vlm.run_text_image(img, prompt, _SYSTEM_PROMPT, config)
        except Exception as exc:               # noqa: BLE001
            print(f"  [gmm_agent] {channel}: VLM error ({exc}); using lowest-mean.")
            return [valid[0]]
        return _parse(raw, valid)

    return decide
