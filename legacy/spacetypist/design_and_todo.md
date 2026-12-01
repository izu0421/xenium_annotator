# spacetypist — design & todo

## Problem

`1_0_zero_shot_gemma4_main.ipynb` works: it calls Gemma-4 on every (cell, channel) pair
to classify protein staining as SIGNAL vs NOISE. With ~29 channels and thousands of
cells this is O(N_cells × N_channels) VLM calls — far too slow for a full Xenium slide.

## Core idea

> **Embed → cluster per channel → VLM once per cluster → propagate.**

1. **Embed** every cell-channel image with a fast vision encoder (SubCell / DINOv2).
2. **Cluster** cells within each channel based on visual similarity.
   Cells that look alike (same intensity, same subcellular pattern) land in the same
   cluster — either genuine signal or systematic noise, not mixed.
3. **Classify one cluster** by showing 3–5 representative images to Gemma-4 and asking
   for a SIGNAL / NOISE call.
4. **Propagate** that call to every cell in the cluster.

VLM calls reduce from N_cells × N_channels → N_clusters × N_channels.
With K=15 clusters per channel: ~100× speedup for a 1 500-cell slide.

---

## Architecture

```
spacetypist/
├── design_and_todo.md
├── config.py          # central config dataclass (paths, model IDs, k, etc.)
├── embed.py           # Step 1 — batch-embed all (cell, channel) images
├── cluster.py         # Step 2 — per-channel clustering (Leiden on kNN graph)
├── select.py          # Step 3a — pick cluster representatives (medoids)
├── vlm.py             # Step 3b — Gemma-4 VLM calls, reuses space_agent logic
├── propagate.py       # Step 4 — merge cluster labels back to cell × channel table
├── pipeline.py        # end-to-end runner (CLI + programmatic)
└── notebooks/
    └── explore.ipynb  # UMAP visualisation, sanity checks
```

No class hierarchy is needed — each module is a thin set of functions.

---

## Step 1 — Embedding (`embed.py`)

**Backbone choice**: SubCell (CellProfiling/subcell-embed) ViT-B/16 MAE trained on
Human Protein Atlas, 2-channel (DAPI + protein), 448×448. Checkpoint
`DNA-Protein_MAE-CellS-ProtS-Pool.pth` downloaded from `s3://czi-subcell-public/models/`.
Fallback: `facebook/vit-mae-base` (3-channel, 224×224) when checkpoint is `None`.

Input handling:
- Xenium protein crops are single-channel uint16 TIF files.
- Two-channel mode: stack [dapi, protein] tensors in [0, 1] (min-max), resize to 448×448.
- Output: `GatedAttentionPooler` (2 attention heads) → **1536-dim** embedding per cell-channel.
- Batch size 64 on GPU.

Output: `embeddings.parquet`
```
cell_id | channel | emb_0 ... emb_1535  (1536-dim SubCell / 768-dim HF fallback)
```

---

## Step 2 — Clustering (`cluster.py`)

Per channel:
1. L2-normalise embeddings.
2. Build a kNN graph (`k=15`, euclidean on L2-normalised = cosine).
3. Run **Leiden** community detection (`leidenalg.RBConfigurationVertexPartition`,
   `resolution=5.0`). Higher resolution → more, smaller clusters.
4. UMAP to 2D (for visualisation only — not used for clustering).

Output: `clusters.parquet`
```
cell_id | channel | cluster_id | umap_x | umap_y
```

---

## Step 3a — Representatives (`select.py`)

For each (channel, cluster) find the 3 images closest to the centroid (Euclidean in
embedding space). Return their file paths.

Edge cases:
- Cluster size < 3 → use all available images.
- Noise cluster (cluster_id == -1 from HDBSCAN) → random sample, label NOISE by default.

---

## Step 3b — VLM classification (`vlm.py`)

Each cluster call composes a **single 3×3 grid image** from up to 9 representative
cells and asks the VLM to classify the **center tile**.

### Image compositing
- Each cluster is represented by its **medoid** image (cell closest to the cluster centroid).
- The image is a **false-colour RGB** crop (224×224 px):
  - **Green channel** = protein staining (min-max normalised uint16 TIF)
  - **Blue channel** = DAPI / nucleus (same normalisation)
  - Red channel = 0
- A **3×3 white grid** is drawn on top of the image (lines at 1/3 and 2/3 of width/height)
  to divide the crop into 9 equal squares, helping the VLM identify the center cell.

### Prompt
```
The image is a single cell crop divided by a 3×3 grid overlay.
Protein channel is shown in GREEN; nucleus (DAPI) is shown in BLUE.

IMPORTANT: examine ONLY the cell in the CENTER square of the 3×3 grid.

Based on the {channel} staining of the CENTER cell and its gene expression context, decide:
  * SIGNAL / NOISE
Return JSON: {"call": "SIGNAL"|"NOISE", "reasoning": "<=40 words"}
```

Output: `cluster_calls.parquet`
```
channel | cluster_id | call | confidence | reasoning | rep_paths (JSON list)
```

---

## Step 4 — Propagation (`propagate.py`)

Left-join `clusters.parquet` with `cluster_calls.parquet` on (channel, cluster_id).
Result: one row per (cell_id, channel) with SIGNAL/NOISE inherited from its cluster.

Write `results.parquet` and `results.csv` (same columns as the current notebook output
so downstream code is compatible).

---

## Step 5 — Pipeline runner (`pipeline.py`)

```python
python -m spacetypist.pipeline \
    --master-sheet  dt_out/dl_dataset/master_sheet.csv \
    --dataset-root  dt_out/dl_dataset \
    --out-dir       spacetypist_out \
    --k             15 \
    --n-reps        3 \
    --backbone      dinov2   # or subcell
```

Stages can be run individually (useful for debugging or re-running only VLM step).

---

## Validation

Compare spacetypist outputs against the hand-labelled ground truth from
`dt_out/dl_dataset/master_sheet_benchmark.csv` (used in `space_agent` evaluation).
Report accuracy, per-channel F1. A good target: ≥0.90 agreement with the
cell-by-cell notebook on benchmark cells.

---

## Todo

### Phase 0 — Scaffolding
- [x] design_and_todo.md
- [x] `config.py` — dataclass with all knobs, sensible defaults
- [x] `__init__.py`
- [x] packages installed in gemma env: tifffile pyarrow hdbscan timm

### Phase 1 — Embedding
- [x] `embed.py` — SubCell ViT-MAE backbone, 2-channel [dapi, protein] input at 448×448,
      `GatedAttentionPooler` (2-head, **1536-dim** output), min-max normalise
- [x] **SubCell weights integrated**: `DNA-Protein_MAE-CellS-ProtS-Pool.pth` from
      `s3://czi-subcell-public/models/`; key remapping handles old HF ViTMAE naming;
      `config.py` defaults point to local checkpoint; `pipeline.py` CLI default fixed
- [x] smoke test ran end-to-end with SubCell + Leiden on GPU 1:
      80 clusters / 29 ch, VLM 80/80 clean, SIGNAL=24% NOISE=76%, ~6 min total

### Phase 2 — Clustering
- [x] `cluster.py` — **Leiden** clustering (kNN graph + `leidenalg`, resolution=1.0),
      UMAP 2D per channel; `leidenalg` + `python-igraph` installed in gemma env
- [x] `select.py` — medoid selection per cluster, return paths
- [x] smoke test with Leiden + SubCell: 80 clusters / 29 channels, VLM 80/80 (no OOM),
      SIGNAL=348 (24%) NOISE=1102 (76%), 50 cells, ~6 min total
- [ ] notebook cell for UMAP scatter coloured by cluster, channel = CD8A

### Phase 3 — VLM
- [x] `vlm.py` — Gemma-4 singleton, multi-image cluster prompt, JSON parsing
- [x] tested on full dataset (all channels, k=15) — full run output in spacetypist_out/full/
- [ ] **3×3 grid + false-colour**: `vlm.py` now composes DAPI (blue) + protein (green) tiles
      into a 672×672 grid; VLM is asked to classify the CENTER cell.
      `n_reps` default raised to 9; delete `representatives.parquet` to regenerate.
- [ ] measure wall-clock time vs cell-by-cell notebook baseline

### Phase 4 — Propagation & output
- [x] `propagate.py` — join + write results.parquet / results.csv
- [x] `pipeline.py` — CLI with --stage flag wiring all stages
- [x] `generate_figures.py` — self-contained HTML report (UMAP, per-channel breakdown)
- [x] `run.sh` — convenience wrapper (smoke / full / per-channel modes)

### Phase 5 — Validation
- [ ] compare vs benchmark, compute accuracy / F1 per channel
- [ ] `notebooks/explore.ipynb` — UMAP visualisation with SIGNAL/NOISE colouring

### Phase 6 — Stretch goals
- [ ] confidence-weighted propagation (low-confidence clusters get a second opinion
      with more representatives)
- [ ] iterative refinement: after first pass, re-cluster high-uncertainty cells and
      re-query VLM
- [ ] SubCell pretrained weights: check paper supplementary / contact authors;
      swap facebook/vit-mae-base encoder once weights are obtained

---

## Notes on SubCell vs DINOv2

SubCell (ViT-B/16, 448×448, 4-channel RGBY, trained on HPA) is the ideal backbone.
The training code in the repo uses `ViTMAEForPreTraining` from HuggingFace with custom
multi-channel input and a contrastive + MAE objective. Pretrained weights are **not**
in the repo; the paper (biorxiv 2024) mentions supplementary data / authors for access.

DINOv2 (`facebook/dinov2-base`, 224×224, 3-channel RGB) is available immediately on
HuggingFace, generalises well to microscopy images without fine-tuning, and produces
768-dim embeddings. It is the practical default until SubCell weights are obtained.

Strategy: design embed.py with a `Backbone` protocol; DINOv2 and SubCell are two
implementations. Swapping is a one-line config change.
