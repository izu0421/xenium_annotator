# xenium_annotator

Call SIGNAL / NOISE for every cell × protein in a Xenium Protein run, using a vision-language
model (Gemma-4 or Claude) to read the stain images, so noisy antibody channels can be masked
before downstream clustering.

**Status: shelved (last work 2026-08-09).** This repo backs up the code for two generations
of the idea so it can be picked up again. The bulk outputs were deleted on 2026-12-01; see
[Data](#data).

```
            v1  spacetypist  (Jun 2026)                v2  aaran  (Jun–Aug 2026)
  every cell×channel crop                        h5 protein counts
        │ SubCell ViT-MAE embed (1536-d)               │ GMM per protein → VLM picks background peak
        ▼                                              ▼ (cheap intensity gate: drop obvious noise)
  Leiden per channel                             square crops (bbox + 50% pad, outline drawn)
        │ 3 medoids / cluster                          │ SubCell embed → kNN (k=30) → medoids
        ▼                                              ▼
  VLM: SIGNAL/NOISE per cluster                  VLM per medoid + RNA-anchored RAG exemplars
        │ propagate                                    │ (matched transcript confirms positives)
        ▼                                              ▼ propagate
  signal_noise_matrix.csv                        signal_noise_matrix.csv
                                                 + linear probe on embeddings (probe/)
                                                 + Opus-labelled training set (1_0_*.ipynb)
```

## v0: `qwen_finetune/` (Apr–Jun 2026)

The first attempt, run from `space_agent/qwen_finetune`: export every cell × channel crop
(`0_1_generate_dataset_scportrait.ipynb`, `generate_dl_dataset.py` → `dt_out/dl_dataset/master_sheet*.csv`),
ask Gemma-4 / Qwen2.5-VL zero-shot for SIGNAL/NOISE per crop (`1_*`, `2_*` notebooks; calls in
`dt_out/dl_dataset/{gemma4,qwen}_composites/`), generate 10k Gemma reasoning traces
(`dt_out/traces_10k.jsonl`), and QLoRA-finetune Qwen2.5-VL on them (`finetune_qwen_qlora.py`).

Why it stopped: the finetuned adapter outputs a constant 0.5 confidence for every marker
(`comparison_qwen_zeroshot_vs_finetuned_marker_summary.csv`, 3–4 cells per marker), and zero-shot
calls are O(cells × channels) VLM calls, which led to spacetypist's embed → cluster → one call per cluster.
Crops (4.55 M images, 103 GB) and intermediate checkpoints were deleted; `master_sheet.csv` is gzipped
here (it is not exactly train ∪ benchmark). The final LoRA adapter (161 MB, over GitHub's limit) and
`dt_out/xenium.h5ad` (174 MB) are kept locally in `/data/yzy21/yy/xenium_annotator/archive/qwen_finetune/`;
the Qwen2.5-VL-7B base weights were deleted from the HF cache.

## Layout

| path | what |
| --- | --- |
| `legacy/spacetypist/` | v1 package. `run.sh` (full run; `USE_CLAUDE=1` for Claude), `smoke.sh`, `design_and_todo.md` |
| `legacy/spacetypist/notebooks/0_0_compare_clustering.ipynb` | raw vs denoised protein clustering comparison (the motivation for v2) |
| `legacy/qwen_finetune/` | v0: zero-shot Gemma/Qwen per crop + Qwen QLoRA (see above) |
| `legacy/aaran/` | v2 package. `design.md` is the full design + ablation plan + open TODOs; `run.sh` runner |
| `legacy/aaran/0_*.ipynb`, `1_0_*.ipynb` | gene-expression clustering, protein ground truth, linear probe, VLM training-set generation |
| `legacy/aaran/reference_bank/`, `aaran/probe/` | portable RAG exemplar bank (v1) and trained linear probes |
| `legacy/aaran/dt/download_data.sh` | fetches the public 10x dataset (Xenium_V1_Human_Kidney_FFPE_Protein_updated, v4.0.0) |

Both packages are run as modules from `legacy/` (`python -m spacetypist.pipeline`,
`python -m aaran.pipeline`) in the `gemma` micromamba env (`spacetypist/environment.yml`).
Paths in `config.py` are relative to that parent (`aaran/out`, `aaran/dt`, `spacetypist_out`);
the SubCell checkpoint is expected at `/home/yzy21/yy/huggingface/subcell/`.

## Data

Harvested outputs are in [`results/`](results/) (same layout as the original output folders;
crops, embeddings and public 10x tables excluded). The one derived file too big for GitHub,
`aaran/dt/gene_expression_annotated.h5ad` (698 MB, built by `0_1_gene_expression_clustering.ipynb`),
stays local at `/data/yzy21/yy/xenium_annotator/archive/aaran/dt/`. What `results/` holds:

- `spacetypist_out/{gemma,claude,full_previous,full,smoke}/`: `results.parquet`
  (2,951,040 cell-channel calls per run), `cluster_calls.parquet`, `clusters*.parquet`,
  `signal_noise_matrix.csv`, `report.html`.
- `aaran/out/`: `gmm_calls.parquet`, `gmm_thresholds.csv`, `gmm_hist/`,
  `crop_index.parquet`, `knn_ckpt/`, `probe_results_full.parquet`, run logs.
- `aaran/out_smoke*/`: smoke runs (calls, reports incl. the `report_v*` RAG variants, UMAPs; no crops/embeddings).
- `aaran/dt/`: derived tables (`protein_ground_truth.parquet`,
  `vlm_train_labels_opus5.parquet`,
  `vlm_train_probe_data_opus5.parquet`, `protein_cluster_calls.parquet`) plus the small 10x
  metadata (panels, `metrics_summary.csv`, annotation geojson).

Deleted (regenerable): SubCell embeddings (4 × 27 GB v1, 24 GB v2), v2 crops (191 GB),
CSV duplicates of `results.parquet`, and the raw 10x download (zips, `morphology*.ome.tif`,
transcripts). v1's input crops (`space_agent/dt_out/dl_dataset`) were already gone.

**To resume v2:** `cp -r results/aaran/dt/* aaran/dt/`, re-run `aaran/dt/download_data.sh`
and unzip the outs bundle into `aaran/dt/` for `morphology.ome.tif`, then rebuild crops +
embeddings with `aaran/run.sh`.

## Where it stopped

- v2 open items (from `aaran/design.md`): measure the reference-bank RAG; per-channel NOISE
  exemplar filter; Gemma-embedder bank vs SubCell; the controlled ablation scored by
  protein↔RNA agreement (harness in `compare_gmm_otsu.ipynb`) was never run.
- Last idea noted: cluster on RNA, keep only high-confidence cells, and train a cell-type
  classifier from the protein signal.

API keys that were hardcoded in three files were replaced with `<REDACTED>`; pass
`ANTHROPIC_API_KEY` from the environment.
