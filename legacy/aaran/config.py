"""Central configuration for aaran — Xenium protein denoising via VLM agents.

The pipeline:
    1. GMM per protein on h5 counts -> Gemma picks background peak -> threshold
    2. background subtraction -> first-pass SIGNAL/NOISE matrix
    3. polygon-masked crop (stain + DAPI, 20% pad) for potential-signal cells
    4. SubCell embedding -> kNN (k=30) -> Gemma on each neighbourhood centroid
    5. propagate centroid call to neighbours -> final signal_noise_matrix.csv
    6. UMAP of SubCell embeddings coloured SIGNAL / NOISE
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    # Xenium output directory (moved here from space_agent/dt).
    dt_dir: Path = Path("aaran/dt")
    out_dir: Path = Path("aaran/out")
    # Per-cell crops are written here (built on demand by segment.py).
    crop_dir: Path = Path("aaran/out/crops")

    # ── Step 1–2: GMM background pre-filter ──────────────────────────────────
    # This is only a *coarse* pre-filter to drop obvious background; the VLM does
    # the real SIGNAL/NOISE discrimination downstream. So the threshold is
    # deliberately lenient: a cell is dropped only if it is very likely
    # (>= gmm_bg_keep_prob) to belong to the background component(s).
    gmm_max_components: int = 3        # fit 1..K components, pick best by BIC
    gmm_log1p: bool = False            # fit GMM on raw intensity (not log1p)
    gmm_min_cells: int = 50            # skip proteins with too few non-zero cells
    # Drop a cell only when P(background) >= this.  Note: with overlapping
    # components the background posterior often peaks around ~0.9 and never
    # reaches 0.95, which collapses the threshold to ~1 (keeps everything).
    # 0.80 is reliably reachable, so the cut lands at the background tail
    # (~mean+1-2 std) instead — a real but still lenient pre-filter.
    gmm_bg_keep_prob: float = 0.80

    # ── Step 3: segmentation crop ────────────────────────────────────────────
    # A SINGLE square crop is taken directly from image coordinates, centred on
    # the polygon's bounding-box centre and sized to the cell's bounding box plus
    # ``crop_pad_pct`` on every side (so the whole cell + a margin is captured).
    # The same crop feeds BOTH the SubCell embedder and the VLM; it is NOT masked
    # to the polygon, so membrane staining that sits just outside the (nucleus-
    # derived) boundary is preserved.  The polygon is stored alongside only so a
    # faint outline can be drawn for the VLM.
    crop_pad_pct: float = 0.50         # 50% larger than the cell bounding box
    crop_size: int = 448               # output crop size (matches SubCell)
    # (legacy, kept for backward compat with old cached crops)
    pad_pct: float = 0.20
    context_pad_pct: float = 1.0

    # ── Step 4a: SubCell embedding ───────────────────────────────────────────
    subcell_checkpoint: str | None = (
        "/home/yzy21/yy/huggingface/subcell/DNA-Protein_MAE-CellS-ProtS-Pool.pth"
    )
    subcell_hf_model: str = "facebook/vit-mae-base"   # fallback if checkpoint None
    cache_dir: str = "/home/yzy21/yy/huggingface"
    embed_batch_size: int = 64
    image_size: int = 448

    # ── Step 4b: kNN neighbourhoods ──────────────────────────────────────────
    knn_k: int = 30                    # neighbours per centroid (legacy set-cover)
    knn_seed: int = 42
    # Neighbourhood grouping method:
    #   "kmeans"   -> budget-controlled MiniBatchKMeans; ``neighbourhood_size``
    #                 directly sets the number of VLM calls (n_cells / size).
    #   "setcover" -> legacy greedy kNN set-cover (fragments into tiny groups;
    #                 avg ~5 members even at k=30, so ~1 VLM call per 5 cells).
    knn_method: str = "kmeans"
    # Target cells per neighbourhood (kmeans mode). One VLM call per neighbourhood,
    # so this is the main speed dial: larger = fewer VLM calls, coarser propagation.
    neighbourhood_size: int = 40

    # ── Step 4c: VLM ─────────────────────────────────────────────────────────
    vlm_model: str = "google/gemma-4-31b-it"
    vlm_tile_size: int = 224
    enable_thinking: bool = False

    # ── Step 4c (ii): Linear Probe Gate ──────────────────────────────────────
    # A fast first-pass classifier (trained in Step 3) that scores every cell.
    # Cells with very high or very low confidence are auto-resolved; the VLM
    # only judges the "uncertain band".
    probe_gate_enabled: bool = True
    probe_path: Path = Path("aaran/probe/probe_v1_rna.joblib")
    # Confidence thresholds in [0, 1].
    # p(NOISE) >= probe_noise_thresh -> auto-label NOISE.
    # p(NOISE) <= probe_signal_thresh -> auto-label SIGNAL.
    # else -> send neighbourhood centroid to VLM.
    probe_noise_thresh: float = 0.85
    probe_signal_thresh: float = 0.15

    # The classifier emits a tiny fixed JSON — measured max output was 72 tokens
    # over 322 real calls (p99=66). 128 gives comfortable headroom; the old 384
    # just wasted decode time (and stalls batched decoding until the longest run).
    max_new_tokens: int = 128
    claude_api_key: str = ""

    # ── Step 4c (RAG): retrieval-augmented few-shot exemplars ────────────────
    # Per channel, pick the most confident true-SIGNAL cells (highest matching-RNA
    # + protein intensity) as labelled reference images shown alongside every
    # query crop, so the model anchors its decision on real positives.
    rag_enabled: bool = True
    rag_n_examples: int = 3            # number of SIGNAL exemplars per channel
    rag_min_gene_count: int = 1        # exemplar medoid must have >= this RNA count

    # ── Step 4c (RAG): retrieval mode ────────────────────────────────────────
    # "static"          -> current behaviour: per-channel top-N RNA-anchored SIGNAL
    #                      exemplars, same set shown for every query in the channel.
    # "reference_bank"  -> query-adaptive: cosine-retrieve the nearest confirmed
    #                      SIGNAL *and* NOISE exemplars from a pre-built, shippable
    #                      bank (works on datasets with no RNA of their own).
    rag_mode: str = "static"
    # Path to the reference bank produced by `python -m aaran.reference_bank build`.
    bank_path: Path = Path("aaran/reference_bank/bank_v1.npz")
    # Which embedder produced the bank vectors (query crops MUST use the same one).
    #   "subcell" -> reuse the fast 2-channel SubCell encoder (embed.py).
    #   "gemma"   -> mean-pooled Gemma vision tokens (same space as the judge VLM).
    bank_embedder: str = "subcell"
    bank_k_signal: int = 2             # nearest confirmed-SIGNAL refs per query
    bank_k_noise: int = 2             # nearest confirmed-NOISE refs per query
    # Build-time exemplar selection (per channel): how many of each class to bank.
    bank_build_n_signal: int = 20
    bank_build_n_noise: int = 20
    # A NOISE exemplar = bright protein (top intensity quantile) but RNA-negative
    # (neighbourhood gene-positive fraction <= this).
    bank_noise_max_gene_frac: float = 0.0
    bank_noise_min_intensity_q: float = 0.60

    # ── Channel filter / dev ─────────────────────────────────────────────────
    # Empty list -> process every protein channel.
    channels: list[str] = field(default_factory=list)
    max_cells: int = 0                 # 0 = no limit (use small N for smoke tests)
    # When max_cells > 0, randomly sample that many cells (with this seed) instead
    # of taking the first N — the leading cells are a spatially contiguous slide
    # region and miss whole cell types (e.g. CD20+ B-cell follicles).
    subset_seed: int = 0

    def out(self, name: str | Path) -> Path:
        return self.out_dir / name
