# jepa — build plan

A concrete, ordered plan for turning `design.md` into working code under
`jepa/scripts/`. Each step lists **what**, **inputs → outputs**, and the
**done-when** check so we can build + verify incrementally.

Target hardware: 3× H100 NVL (95 GB). Single-GPU training is fine; multi-GPU is
a stretch goal. Qwen2.5-VL-7B-Instruct is already cached locally.

---

## Ground truth (verified against disk)

- **Crops already exist** at `/home/yzy21/yy/aaran/out/crops/<CHANNEL>/<cell_id>.tif`
  - 15 protein channels, ~1.03 M crops total (CD8A alone ≈ 118 k).
  - Each TIF has **3 pages**: `page0=DAPI`, `page1=protein`, `page2=boundary mask`.
  - We only need pages 0–1 for the image view (boundary is optional context).
  - There is **no** `crop_index.parquet` — we build our own index by globbing.
- **RNA counts**: `aaran/dt/cell_feature_matrix.h5`, `Gene Expression` block,
  405-gene panel. Reuse `aaran.data.load_gene_counts` / a full-panel loader.
- **Reuse (do not re-implement)**: `aaran.data` (h5 + polygon + channel loaders,
  `PROTEIN_TO_GENE`), `aaran.segment.make_crops` (crop cache), `aaran.config`.

---

## Module-by-module plan

### 0. `config.py` — single source of truth  ← build first
- **What**: a `Config` dataclass with all paths, dims, LoRA, EMA, optimiser,
  and data-subset knobs. Points at `../aaran/dt`, `../aaran/out/crops`, and the
  local Qwen snapshot. Provides an `aaran_config()` helper that returns a
  configured `aaran.config.Config` so we can call `aaran.data` cleanly.
- **Done when**: `python -m scripts.config` prints resolved paths that exist.

### 1. `data.py` — paired-cell dataset  (M1)
- **What**:
  - `build_index(cfg)` → DataFrame `[cell_id, channel, crop_path]` by globbing
    the crop cache (cached to `out/pairs_index.parquet`).
  - `load_rna(cfg)` → `(cell_ids, [N,405] log1p matrix, gene_names)` via
    `aaran.data` (`Gene Expression` block, full panel).
  - `split_by_cell(index, cfg)` → train/val split **by `cell_id`** (fixed seed),
    written to `out/train.parquet` / `out/val.parquet`.
  - `PairedCellDataset` → yields `(image[2,H,W] float, channel_name, rna[405])`.
    - image: read pages 0–1, resize to `crop_size`, per-channel normalise.
    - rna: `log1p` count vector for that `cell_id`.
  - `collate` + a Qwen-aware image transform (2→3 channel stack).
- **Done when**: a `DataLoader` over a 256-cell subset yields correct shapes;
  `image` is `[B,2,S,S]`, `rna` is `[B,405]`, `channel` is a list of names.

### 2. `models/rna_encoder.py`  (M2)
- **What**: MLP `405 → 1024 → D` with LayerNorm + GELU; L2-normalise output
  (config flag). From scratch.
- **Done when**: forward on `[B,405]` → `[B,D]`.

### 3. `models/image_encoder.py`  (M2)
- **What**: load `Qwen2.5-VL-7B-Instruct` vision tower from the local snapshot,
  a 2→3 channel stem (stack `[DAPI, protein, mean]`), mean-pool patch tokens,
  project to `D`. Attach **LoRA** to attention/MLP projections; freeze base.
  Channel name is embedded via the processor's text prompt (one VLM, all
  channels). Start with vision-tower-only path for tractability; keep a flag to
  use the full VLM text+vision fusion later.
- **Done when**: forward on `([B,2,S,S], channel_names)` → `[B,D]`; only LoRA +
  projection + stem params report `requires_grad=True`.

### 4. `models/heads.py`  (M3)
- **What**: `HeadA` (img→rna) and `HeadB` (rna→img), each a 2-layer MLP `D→D`.
- **Done when**: forward `[B,D]` → `[B,D]`.

### 5. `models/jepa.py`  (M3)
- **What**: wrapper holding online encoders + **EMA target** copies of both;
  `sg[·]` on targets; combined loss:
  `L = (1-cos(HeadA(z_img), t_rna)) + (1-cos(HeadB(z_rna), t_img)) + λ·VICReg`.
  `ema_update(m)` step; collapse metrics (embedding std / effective rank).
- **Done when**: one forward/backward on a tiny batch decreases loss; EMA step
  changes target weights; std stays > 0 (no instant collapse).

### 6. `train.py`  (M4)
- **What**: AMP (bf16 on H100), grad accumulation, cosine LR + warmup,
  checkpoint save/resume, val loop, collapse monitor, TensorBoard/CSV logging.
  CLI flags for smoke (`--max-cells`) vs full run.
- **Done when**: smoke run on a few hundred cells shows loss ↓ and std stable;
  writes `out/ckpt/best.pt`.

### 7. `eval.py`  (M5)
- **What**: cross-modal retrieval recall@{1,5,10} (img→rna, rna→img), mean
  cosine alignment on val, UMAP coloured by channel (and `aaran` SIGNAL/NOISE
  if available).
- **Done when**: prints recall table + saves `out/umap.png`.

### 8. `embed.py`  (M5)
- **What**: export aligned per-cell embeddings (`z_img`, `z_rna`, mean) →
  `out/embeddings.parquet`.
- **Done when**: parquet has one row per `(cell_id, channel)` with `D`-dim cols.

### 9. `run.sh`  (M5)
- **What**: end-to-end smoke (`--max-cells 512`) then full run; documents usage.

---

## Build order & checkpoints

1. `config.py`  → paths resolve.
2. `data.py`    → dataloader shapes (smoke subset).
3. `rna_encoder.py` + `heads.py` → cheap, CPU-testable.
4. `image_encoder.py` → GPU; verify frozen/trainable param split.
5. `jepa.py`    → loss decreases on a tiny batch.
6. `train.py`   → smoke run (few hundred cells), no collapse.
7. `eval.py` / `embed.py` / `run.sh`.

Each step is committed only after its **done-when** check passes.

---

## Key design choices (locked for v1)

- **`D = 768`**, L2-normalise encoder outputs before the predictor heads.
- **RNA**: full **405-gene** panel, `log1p`. (Marker-subset is an ablation.)
- **Image**: Qwen **vision tower** pooled tokens (not last hidden state) for v1.
- **2→3 channels**: stack `[DAPI, protein, mean(DAPI,protein)]` via a fixed stem
  (learned 2→3 conv is an ablation).
- **Loss**: cosine predictor loss + **EMA** targets; **VICReg** term behind a
  `λ` flag (default on, small) as a collapse guard.
- **Split**: by `cell_id`, seed `42`.

## Open questions (carried from design.md)
- Learned 2→3 stem vs fixed stack — decide after smoke run.
- Full VLM (text+vision fusion) vs vision-tower-only — v1 uses vision tower.
- VICReg weight `λ` — tune if EMA-only shows collapse (std → 0).
