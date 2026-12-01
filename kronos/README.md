# kronos-jepa

Cross-modal **JEPA v2** for Xenium spatial multi-omics, built on **frozen
foundation-model encoders** instead of end-to-end finetuning:

- **Image/stain view** — each per-cell, per-marker crop is embedded with a
  frozen vision backbone. Two interchangeable backends
  (`config.image_backend`):
  - **`dinov2`** (active) — DINOv2 ViT-B/14 over the dual-colour crop
    `[DAPI, protein, mean]`. DINOv2 is marker-blind, so a **learned marker
    embedding** (per-channel `nn.Embedding`, 32-d) is concatenated before
    the stain projector to restore marker identity.
  - **`kronos`** (ready, blocked) — KRONOS (Mahmood Lab spatial-proteomics
    FM, natively marker-aware). Weights are gated on HF; our access request
    is still awaiting review.
- **RNA/GEX view** — per-cell gene expression is embedded with **scVI**
  (NB-VAE over raw 405-gene panel counts, 32-d latent).
- **JEPA** — small trainable projector MLPs map both frozen embedding spaces
  into a shared 256-d latent space, trained with the VICReg objective proven
  in v1 (`../qwen`).

Because both backbone encoders are frozen and embeddings are precomputed,
JEPA training is minutes per epoch (MLPs over cached vectors), vs ~8 h/epoch
for v1's end-to-end Qwen-LoRA tower.

### Intensity normalisation (fixed 2026-08-17)

The first full run (below, kept as `out/prenorm_fix_backup/`) normalised each
crop **independently**: `pixel / pixel.max()` per crop, per channel. For a
protein stain that throws away exactly the signal that should correlate with
abundance/expression — a dim cell and a bright cell with the same relative
spatial pattern become indistinguishable once each is stretched to fill
[0, 1] on its own. This is a likely contributor to the near-chance retrieval
in that run.

Fix: normalise **globally** instead (`scripts/norm_stats.py` +
`embed_dinov2.py`).
- For each channel, sample crops and take each crop's own 99th-percentile
  pixel value (log1p space) as a per-cell "how bright does this get"
  summary — raw pixels are mostly uniform background, so pooling raw pixels
  directly would just measure the background floor, not abundance.
- Take the 1st/99th percentile of *that per-crop summary* across sampled
  crops as fixed `[lo, hi]` bounds per channel (`out/norm_stats.json`).
- Every crop is clipped/rescaled with the *same* fixed bounds, so a cell
  that's genuinely brighter than another stays brighter after
  normalisation, instead of both being rescaled to fill [0, 1].
- DAPI is normalised the same way (its own per-channel bounds), since it's
  imaged in the same round as the paired protein marker.

Caveat: percentile clipping is dataset-wide, so it doesn't correct for
imaging-session/batch drift across markers — worth checking if retrieval
is still weak after this fix.

## Pipeline

```
1a. embed_dinov2.py  crops (aaran cache) ──DINOv2──▶ out/dinov2_embeddings.parquet   [DONE]
1b. embed_kronos.py  crops (aaran cache) ──KRONOS──▶ out/kronos_embeddings.parquet   [blocked: gated]
2.  embed_scvi.py    cell_feature_matrix.h5 ──scVI──▶ out/scvi_embeddings.parquet    [DONE]
3.  train.py         frozen embeddings ──JEPA (VICReg)──▶ out/ckpt/{last,best}.pt    [RUNNING]
4.  eval.py          retrieval recall@k, alignment gap, UMAP
5.  export.py        fused per-(cell,stain) embeddings ──▶ out/jepa_embeddings.parquet
6.  assess/01_benchmark.ipynb   4-way embedding benchmark
```

## Status (2026-08-17)

| artifact | state |
|---|---|
| `out/scvi_embeddings.parquet` | ✅ 465,534 cells × 32 (scVI NB, 50 epochs, model in `out/scvi_model/`) |
| `out/norm_stats.json` | ✅ global per-channel intensity bounds (`norm_stats.py`) |
| `out/dinov2_embeddings.parquet` | 🚧 re-embedding with global normalisation (was ✅ per-crop-max-normed, see below) |
| `out/ckpt/{last,best}.pt` | ⬜ retrain pending re-embed (fresh run, no auto-resume from the old checkpoint) |
| `out/jepa_embeddings.parquet` | ⬜ after training (`export.py`) |
| `out/prenorm_fix_backup/` | old per-crop-max-normed run's `ckpt/`, `jepa_embeddings.parquet`, `benchmark_summary.csv`, `umap.png`, `logs/` — kept for before/after comparison |
| KRONOS backend | ⛔ HF access "awaiting review"; `embed_kronos.py` verified against the real API and ready |

Previous full run (2026-08-13, per-crop-max normalisation): 30 epochs
completed, val recall@1 ≈ 0.001–0.013 (near chance) though no
representational collapse (paired/unpaired cosine gap ~0.44–0.49).
`assess/01_benchmark.ipynb` showed JEPA-fused embeddings underperforming
plain scVI on GEX-prediction R² (0.17 vs 0.38) but beating raw
scVI/DINOv2/concat baselines on clustering silhouette. Likely contributor:
per-crop intensity normalisation (fixed above) — re-running now to see if
retrieval improves.

## Setup

Uses the existing `jepa` micromamba env (python 3.11). Added on top of it:
`scvi-tools`, `anndata`, `scanpy`, `timm`, `git+KRONOS` — which upgraded
torch to 2.13+cu130 (torchvision re-pinned to match).

```bash
micromamba activate jepa
# KRONOS weights (gated): huggingface-cli login, then request access at
# https://huggingface.co/MahmoodLab/KRONOS   (still pending for us)
```

Data is reused from the sibling `../../aaran` project (crop cache +
`cell_feature_matrix.h5`) and the v1 pair index
(`../qwen/out/pairs_index.parquet`); nothing is re-cropped.

## Run

```bash
cd scripts
./run.sh embed     # step 1 + 2 (slow, once)
./run.sh smoke     # tiny JEPA train + eval sanity check
./run.sh full      # full JEPA train -> eval -> export
```

Or manually, as run for the current artifacts:

```bash
python embed_scvi.py --gpu 1        # ~15 min
python embed_dinov2.py --gpu 1      # ~1.5 h
python train.py --gpu 1             # ~1-2 h (30 epochs)
python eval.py && python export.py --split all
```

## Layout

```
scripts/
  config.py            paths + dims + backend switch + JEPA knobs
  norm_stats.py        global per-channel intensity normalisation bounds (run before embed_dinov2.py)
  embed_dinov2.py      per-(cell,channel) DINOv2 stain embeddings (active)
  embed_kronos.py      per-(cell,channel) KRONOS stain embeddings (gated)
  embed_scvi.py        per-cell scVI GEX embeddings
  data.py              paired dataset over the cached embedding tables
                       (channel names -> LongTensor idx via channel_vocab)
  models/
    projectors.py      MLP projectors: img_dim(+marker)->D, scvi_dim->D
    jepa.py            VICReg JEPA + learned marker embedding
  train.py             training loop (fast: MLPs only)
  eval.py              retrieval recall@k, alignment, UMAP
  export.py            fused embedding export
  run.sh               embed / smoke / full
assess/
  01_benchmark.ipynb   scVI vs DINOv2 vs concat vs JEPA-fused benchmark
```
## TODO

- [x] Verify `embed_kronos.py` against the real KRONOS API
      (`x [B,markers,H,W]`, `marker_ids` list of tensors → `marker_feats[:,0]`).
- [x] Environment setup (reused `jepa` env; no new env).
- [x] scVI + DINOv2 embedding export.
- [x] Smoke JEPA train.
- [x] Full JEPA train (2026-08-13) → weak retrieval (near-chance recall@1).
- [x] Diagnose weak retrieval → per-crop max-normalisation was erasing
      cross-cell intensity differences (see "Intensity normalisation" above).
- [ ] Global-normalisation fix: re-embed (`norm_stats.py` → `embed_dinov2.py`)
      → retrain (fresh, no auto-resume) → `eval.py` → `export.py` (running).
- [ ] Re-run `assess/01_benchmark.ipynb` on the new embeddings and compare
      against `out/prenorm_fix_backup/benchmark_summary.csv`.
- [ ] **Benchmarking** — `assess/01_benchmark.ipynb` (built; JEPA arms need
      the export, scVI/DINOv2/concat sections runnable now):
      1. **scVI only** (transcriptomics baseline, per cell)
      2. **DINOv2 only** (stain baseline, per cell-channel)
      3. **Naive concat** — scVI ⊕ DINOv2, no training
      4. **JEPA fused** — our projected/aligned embeddings
      Tasks & metrics:
      - clustering: KMeans k=15 → silhouette + cross-variant ARI/NMI
      - cross-modal retrieval recall@1/5/10 (JEPA arms)
      - signal/noise artefact AUROC (logistic probe, 5-fold CV) vs manual
        labels (`../qwen/assess/annotations/annotations_final.csv`)
      - kNN GEX prediction from image-side embedding (variance-weighted R²)
      - UMAPs by channel
- [ ] Swap in KRONOS backend when gated access is approved; re-run 1b → 6
      and add `kronos` as a fifth benchmark arm.
- [ ] Compare against v1 (`../qwen` Qwen-LoRA JEPA) on the same metrics.