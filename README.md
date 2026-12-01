# jepa

Cross-modal **Joint-Embedding Predictive Architecture** for Xenium spatial
multi-omics: it learns aligned per-cell embeddings by predicting one modality's
latent from the other.

- **Image/shape view** — the `[DAPI, protein]` morphology crop, encoded by a
  **Qwen2.5-VL** vision tower finetuned with **LoRA**.
- **RNA view** — the per-cell 405-gene transcript vector, encoded by an MLP.
- **Objective** — Head A predicts the RNA embedding from the image embedding,
  Head B predicts the image embedding from the RNA embedding, against
  **EMA target** encoders (BYOL/I-JEPA style), with an optional VICReg
  variance/covariance collapse guard.

See [`design.md`](design.md) for the full rationale and
[`scripts/plan.md`](scripts/plan.md) for the build plan.

## Status: shelved (last work 2026-08-21; archived 2026-12-01)

| dir | what | state |
| --- | --- | --- |
| repo root | v1: Qwen2.5-VL LoRA image tower + RNA MLP, VICReg/EMA JEPA; `assess/` = Streamlit annotator, 100-per-channel human labels (`annotations_final.*`), Gemma-4 zero-shot autolabels | trained; ~8 h/epoch |
| [`kronos/`](kronos/README.md) | v2: frozen encoders (DINOv2 image + marker embedding, scVI RNA) with small VICReg projectors; KRONOS backbone written but its HF weights were never granted | trained + benchmarked |
| [`legacy/`](legacy/README.md) | predecessors qwen_finetune (v0), spacetypist and aaran (VLM SIGNAL/NOISE callers) + their `results/` | deleted locally |
| [`human_world/`](human_world/PROGRESS.md) | separate design note: a JEPA "world model" over Tabula Sapiens v2 + Wells 2025 cells (organ/donor context → target cell) | design only, never trained; data were public CELLxGENE downloads |

Why it stopped (`kronos/results/benchmark_summary.csv`, post intensity-fix run):
cross-modal retrieval recall@1 = 0.015 (recall@10 = 0.089), and the JEPA image embedding
predicts gene expression worse than its own frozen input (kNN R² 0.088 vs DINOv2 0.112;
scVI alone 0.391). The pre-fix run is in `kronos/results/prenorm_fix/`.

In git: `results/` (v1 splits, pair index, logs, UMAPs) and `kronos/results/` (benchmark,
best checkpoint 40 MB, scVI model, marker attention weights, splits). Deleted, not in git:
v1 checkpoints (1.5 GB each), all embedding tables (v1 10.7 GB; v2 DINOv2/KRONOS/JEPA/scVI),
backup checkpoint folders, and the aaran crop cache both versions read (regenerate with
`legacy/aaran/segment.py` after `legacy/aaran/dt/download_data.sh`).

## Setup

```bash
micromamba create -f environment.yml -y
micromamba activate jepa
```

Data and crops are reused from the sibling `../aaran` project (crop cache +
Xenium `cell_feature_matrix.h5`); nothing is re-cropped.

## Run

```bash
cd scripts
./run.sh smoke     # sanity run on 512 cells (data + train + eval)
./run.sh full      # full train -> eval -> export embeddings
```

Or step by step (run from `scripts/`):

```bash
python config.py                          # verify paths
python data.py                            # build index + a small split, sanity batch
python train.py --num-workers 8           # train (writes out/ckpt/{last,best}.pt)
python eval.py                            # recall@k, alignment, out/umap.png
python embed.py --split all               # out/embeddings.parquet
```

## Outputs (`out/`)

| file | contents |
|------|----------|
| `pairs_index.parquet` | every `(cell_id, channel, crop_path)` |
| `rna_log1p.npz` | cached log1p 405-gene matrix |
| `train.parquet` / `val.parquet` | split-by-cell indices |
| `ckpt/best.pt`, `ckpt/last.pt` | checkpoints |
| `umap.png` | UMAP of fused embeddings by channel |
| `embeddings.parquet` | per-`(cell,channel)` `img_*`, `rna_*`, `emb_*` vectors |

## Layout

```
scripts/
  config.py              Config dataclass + aaran bridge
  data.py                paired dataset, split-by-cell, loaders
  models/
    rna_encoder.py       MLP RNA encoder
    image_encoder.py     Qwen2.5-VL vision tower + LoRA + projection
    heads.py             Head A / Head B predictors
    jepa.py              online+EMA encoders, loss, EMA update
  train.py               AMP, cosine LR, EMA ramp, ckpt, val
  eval.py                retrieval recall@k, alignment, UMAP
  embed.py               export aligned embeddings
  run.sh                 smoke / full pipeline
```

## Annotation Web App

You can run the annotation notebook workflow as a small Streamlit app:

```bash
micromamba activate jepa
pip install -r assess/requirements-webapp.txt
streamlit run assess/annotation_webapp.py
```

For GitHub deployment, push this repository and point your app host
(for example Streamlit Community Cloud) at:

- App file: `assess/annotation_webapp.py`
- Requirements: `assess/requirements-webapp.txt`

To enable in-app commits of annotations back to GitHub, set a token in
Streamlit secrets (with `repo` scope for private repos, or `contents:write`
for fine-grained tokens):

```toml
[github]
token = "ghp_xxx"
```

Then use the app sidebar `GitHub Sync` controls. You can either click
`Commit CSV to GitHub` manually, or enable `Auto-commit to GitHub` and choose
`Auto-commit every N saves` to push annotations in batches while you label.

## Predecessors (`legacy/`)

`legacy/` holds the two earlier SIGNAL/NOISE pipelines this work grew out of:
`spacetypist` (v1: embed → Leiden → VLM per cluster) and `aaran` (v2: GMM gate →
kNN medoids → VLM with RNA-anchored RAG, whose crop cache this project reused).
See [`legacy/README.md`](legacy/README.md).
