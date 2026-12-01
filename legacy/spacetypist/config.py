"""Central configuration dataclass for spacetypist."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    master_sheet: Path = Path("dt_out/dl_dataset/master_sheet.csv")
    dataset_root: Path = Path("dt_out/dl_dataset")
    out_dir: Path = Path("spacetypist_out")

    # ── Embedding ──────────────────────────────────────────────────────────
    # SubCell public weights (2-channel MAE, DNA/DAPI + Protein, 448×448).
    # Downloaded from s3://czi-subcell-public/models/DNA-Protein_MAE-CellS-ProtS-Pool.pth
    # Set to None to fall back to facebook/vit-mae-base (3-channel, 224×224).
    subcell_hf_model: str = "facebook/vit-mae-base"
    subcell_checkpoint: str | None = "/home/yzy21/yy/huggingface/subcell/DNA-Protein_MAE-CellS-ProtS-Pool.pth"
    cache_dir: str = "/home/yzy21/yy/huggingface"
    embed_batch_size: int = 64
    # 448 matches the SubCell checkpoint; use 224 with the HuggingFace fallback
    image_size: int = 448

    # ── Clustering ─────────────────────────────────────────────────────────
    leiden_resolution: float = 1.0  # higher → more, smaller clusters
    leiden_n_neighbors: int = 15    # kNN graph connectivity for Leiden
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1

    # ── VLM ────────────────────────────────────────────────────────────────
    # n_reps now populates a 3×3 grid: 9 cells (first = medoid → center tile).
    # Delete representatives.parquet if changing this from an older run.
    n_reps: int = 1                              # cluster members shown in the 3×3 grid
    vlm_tile_size: int = 224                     # pixel size of each grid tile (3×tile → 672px)
    vlm_model: str = "google/gemma-4-31b-it"
    enable_thinking: bool = False                # faster for short cluster prompts
    max_new_tokens: int = 384
    # Anthropic API key — required when vlm_model starts with "claude-"
    claude_api_key: str = ""

    # ── Channel filter ─────────────────────────────────────────────────────
    # Empty list → process every protein_*_image column in master_sheet
    channels: list[str] = field(default_factory=list)

    # ── Dev / testing ──────────────────────────────────────────────────────
    # 0 = no limit; set to e.g. 500 for a quick smoke test
    max_cells: int = 0
    # smoke_compare stage: how many clusters to compare, and which Claude model to use
    smoke_n: int = 3
    claude_model: str = "claude-opus-4-8"

    def out(self, name: str | Path) -> Path:
        """Return an absolute path inside out_dir."""
        return self.out_dir / name
