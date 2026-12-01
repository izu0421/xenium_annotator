# jepa — design

## Problem

Xenium (spatial multi-omics) gives us, for every cell, two *paired* views of the
same underlying biology:

1. **Image / shape view** — the protein antibody stain + DAPI morphology crop
   (from `../aaran/dt/morphology_focus/*.ome.tif`, cropped per cell by
   `../aaran/segment.py`).
2. **RNA view** — the per-cell transcript count vector (405-gene Xenium panel,
   `Gene Expression` block of `cell_feature_matrix.h5`).

These two modalities are noisy *individually* (antibody staining bleeds; RNAw
counts are sparse) but agree on the true cell state. We want a model that learns
that shared latent structure by **predicting one modality's embedding from the
other's** — a Joint-Embedding Predictive Architecture (JEPA).

**Goal:** finetune a **Qwen2.5-VL** vision-language model (as the image/shape
encoder) with a JEPA objective so that:

- **Head A** predicts the **RNA embedding** from the **Protein/Shape embedding**.
- **Head B** predicts the **Protein/Shape embedding** from the **RNA embedding**.

The resulting encoders produce cross-modally aligned, denoised per-cell
embeddings useful for cell-typing, SIGNAL/NOISE calling (as in `aaran`), and
retrieval.

---

## Why JEPA (not contrastive, not generative)

- **JEPA predicts in latent space**, not pixel/count space — it ignores
  unpredictable per-modality noise (exactly the Xenium problem) and keeps only
  what one view can say about the other.
- Unlike contrastive learning it needs **no negative sampling** and is robust to
  the fact that many cells look alike (huge false-negative rate for a naive
  InfoNCE over cells).
- A **target encoder updated by EMA** (BYOL/I-JEPA style) prevents collapse
  without negatives.

---

## Architecture overview

```
        Protein/Shape crop                     RNA count vector
     [DAPI, protein] 448px TIF              [405] log1p transcripts
                │                                    │
                ▼                                    ▼
   ┌───────────────────────────┐          ┌────────────────────────┐
   │  Qwen2.5-VL vision tower   │          │   RNA MLP encoder       │
   │  (LoRA-finetuned)          │          │   (from scratch)        │
   │  → z_img  [D]              │          │   → z_rna  [D]          │
   └───────────────────────────┘          └────────────────────────┘
            │      │                              │      │
            │      └──────────► Head A ───────────┼──► \hat z_rna
            │                (img → rna)          │
     Head B ◄──────────────────────────────┘     │
   (rna → img)  \hat z_img                        │
            │                                     │
            ▼                                     ▼
   target z_img (EMA)                     target z_rna (EMA)
            │                                     │
            └───── smooth-L1 / cosine pred loss ──┘

  L = L_A( headA(z_img) , sg[z_rna_tgt] )
    + L_B( headB(z_rna) , sg[z_img_tgt] )
    (+ optional VICReg variance/covariance regulariser to prevent collapse)
```

- **Image/Shape encoder:** `Qwen/Qwen2.5-VL-7B-Instruct` (already cached at
  `/home/yzy21/yy/huggingface/models--Qwen--Qwen2.5-VL-7B-Instruct`). Use the
  **vision tower + a small projection head**, finetuned with **LoRA** to keep it
  tractable on a single GPU. Mean-pool the vision tokens → project to `D`.
- **RNA encoder:** a light MLP (`405 → 1024 → D`, LayerNorm + GELU) trained from
  scratch on `log1p` counts (optionally the 29 panel genes that match the
  protein markers via `PROTEIN_TO_GENE`, plus the full panel).
- **Predictor heads A & B:** 2-layer MLPs (`D → D`), the JEPA "predictors".
- **Target encoders:** EMA copies of both encoders; gradients stop through them
  (`sg[·]`). This is the anti-collapse mechanism.
- **Embedding dim `D`:** 768 (config-driven).

---

## Data

Source: `../aaran/dt/` (Xenium Human Kidney FFPE Protein).

Per training example = one **(cell, protein-channel)** pair:
- **Image:** the square `[DAPI, protein]` crop from `../aaran/segment.py`
  (reuse its crop cache under `../aaran/out/crops/`; do **not** re-implement
  cropping).
- **RNA:** that cell's `Gene Expression` count vector from
  `cell_feature_matrix.h5` (via `aaran.data.load_gene_counts` / a full-panel
  loader), `log1p`-normalised.
- **Channel token:** the protein marker name (e.g. `CD8A`) is passed to Qwen in
  the text prompt so one VLM handles all channels.

Splitting: split **by cell** (not by crop) into train/val so no cell leaks
across splits. Use a fixed seed.

Reuse from `aaran` (import as a sibling package or via path): `data.py`
(h5/polygon/channel loaders, `PROTEIN_TO_GENE`), `segment.py` (crop cache),
`config.py` conventions.

---

## Training objective (detail)

For a batch of paired `(image, rna)`:

1. Online: `z_img = proj_img(qwen(image, channel))`, `z_rna = enc_rna(rna)`.
2. Target (no grad, EMA weights): `t_img`, `t_rna`.
3. `pred_rna = HeadA(z_img)` ; `pred_img = HeadB(z_rna)`.
4. Loss:
   - `L_A = 1 - cos(pred_rna, sg[t_rna])`  (or smooth-L1 on L2-normalised)
   - `L_B = 1 - cos(pred_img, sg[t_img])`
   - `L = L_A + L_B + λ · L_vicreg(z_img, z_rna)` (variance + covariance terms;
     optional, guards against collapse if EMA alone is not enough).
5. EMA update of target encoders: `θ_tgt ← m·θ_tgt + (1-m)·θ_online`.

Metrics: cosine alignment on val, cross-modal **retrieval recall@k**
(image→rna and rna→image), and embedding-rank / std (collapse monitor).

---

## Repo layout (proposed)

```
jepa/
  design.md                ← this file
  README.md
  requirements.txt
  config.py                ← dataclass Config (paths, dims, LoRA, EMA, lr…)
  data.py                  ← PairedCellDataset (crop + RNA), split-by-cell
  models/
    image_encoder.py       ← Qwen2.5-VL vision tower + LoRA + projection
    rna_encoder.py         ← MLP RNA encoder
    heads.py               ← Head A / Head B predictors
    jepa.py                ← JEPA wrapper: online+target encoders, EMA, loss
  train.py                 ← training loop, AMP, checkpointing, val
  eval.py                  ← retrieval recall@k, alignment, UMAP
  embed.py                 ← export per-cell aligned embeddings (parquet)
  run.sh                   ← end-to-end smoke + full run
```

---

## Milestones / TODO

### M0 — scaffolding
- [ ] Create repo layout above; `requirements.txt`
      (`torch`, `transformers`, `peft`, `accelerate`, `tifffile`, `h5py`,
      `pandas`, `scipy`, `tqdm`).
- [ ] `config.py` with a `Config` dataclass (paths to `../aaran/dt`,
      crop cache, Qwen checkpoint, `D`, LoRA rank, EMA momentum, lr, batch).

### M1 — data pipeline
- [ ] `data.py`: load protein+gene counts and polygons by reusing `aaran.data`.
- [ ] Build the paired index `(cell_id, channel, crop_path, rna_vector)`;
      reuse `../aaran/out/crops/` (call `aaran.segment` to fill missing crops).
- [ ] `PairedCellDataset` returning `(image_tensor, channel_name, rna_tensor)`.
- [ ] Split by cell; write `train.parquet` / `val.parquet` index.
- [ ] Sanity check: dataloader yields correct shapes on a small subset.

### M2 — encoders
- [ ] `image_encoder.py`: load Qwen2.5-VL, wrap vision tower, mean-pool tokens,
      add projection to `D`, attach LoRA adapters; freeze base weights.
- [ ] `rna_encoder.py`: MLP `405→1024→D` with LayerNorm/GELU.
- [ ] Verify forward passes produce `[B, D]` embeddings on CPU/GPU.

### M3 — JEPA core
- [ ] `heads.py`: Head A (img→rna) and Head B (rna→img) predictors.
- [ ] `jepa.py`: online+EMA target encoders, `sg` on targets, combined loss
      (cosine + optional VICReg), EMA update step.
- [ ] Unit test: one forward/backward step decreases loss on a tiny batch.

### M4 — training
- [ ] `train.py`: AMP, grad accumulation, cosine LR schedule, warmup,
      checkpoint save/resume, val loop, collapse monitor (embedding std/rank).
- [ ] Smoke run on a few hundred cells; confirm loss drops, no collapse.
- [ ] Full run; save best checkpoint by val cosine alignment.

### M5 — evaluation & export
- [ ] `eval.py`: cross-modal retrieval recall@{1,5,10}, alignment, UMAP plot
      coloured by (a) protein channel, (b) `aaran` SIGNAL/NOISE if available.
- [ ] `embed.py`: export aligned per-cell embeddings → `out/embeddings.parquet`.
- [ ] `run.sh`: smoke + full pipeline; document in `README.md`.

### M6 — stretch
- [ ] Ablations: Head A only vs Head B only vs both; EMA vs VICReg-only.
- [ ] Feed aligned embeddings back into the `aaran` SIGNAL/NOISE classifier.
- [ ] Try full 405-gene RNA encoder vs marker-subset.

---

## Proof-of-concept results (test dataset)

First end-to-end run on the Xenium Human Kidney test data (VICReg objective,
early checkpoint ~epoch 3/10). Evaluated on 103k held-out val cells; see
`assess/poc_summary.ipynb`.

- **Alignment is real.** Paired cross-modal cosine **0.68** vs random-unpaired
  **0.24** (gap **0.44**), with a cleanly bimodal distribution — the model maps
  the protein/shape and RNA views of the same cell to the same place.
- **No collapse.** Effective rank ≈ **48** per modality (of 768); per-dim std
  healthy. The EMA + VICReg guard fixes the earlier BYOL collapse.
- **Retrieval far above chance.** Cross-modal recall@1 ≈ 0.03 (chance ≈ 2.5e-4),
  recall@10 ≈ 0.17 — ~100× chance and still rising when training stopped.
- **Biologically coherent.** Per-channel alignment tracks marker specificity:
  CD20 (0.78) and CD138 (0.73) best, GranzymeB (0.57) weakest.
- **Fusion adds structure.** The fused (RNA+protein mean) embedding clusters
  differently from either single view: ARI(fused,protein)=0.43,
  ARI(fused,RNA)=0.52, while ARI(protein,RNA)=0.25 — the joint space is a genuine
  blend, not a copy of either modality.
- **Qwen is being trained.** LoRA adapters on the vision tower are non-zero
  (`lora_B` mean-norm ≈ 4.8); only the pretrained base is frozen, by design.

**Conclusion:** the cross-modal JEPA concept is validated on the test data —
stable, collapse-free, biologically sensible alignment. Absolute retrieval would
improve with more training (the run reached only ~epoch 3 of 10, throttled by
shared-GPU contention).

---

## Open questions
- Embedding dim `D` and whether to L2-normalise before the predictor.
- Which Qwen sub-module to tap (vision tower pooled tokens vs last hidden state)
  and how the 2-channel `[DAPI, protein]` crop maps to Qwen's 3-channel RGB
  input (replicate/stack channels vs a learned 2→3 stem).
- RNA input: full 405-gene panel vs the 29 marker-matched genes.
- Loss form: cosine vs smooth-L1; include VICReg or rely on EMA alone.
