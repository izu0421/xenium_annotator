# aaran — design

## Problem

Xenium protein (antibody) staining is **very noisy** and dominated by background.
A large fraction of per-cell protein counts are not real signal — they are background
bleed, autofluorescence, or non-specific binding. Naively clustering on raw protein
counts (see `spacetypist_out/gemma/0_0_compare_clustering.ipynb`) mixes true biology
with noise.

**Goal:** use AI agents (Gemma / Claude vision-language models) to **denoise** the
Xenium protein matrix — produce a per-cell × per-protein **SIGNAL / NOISE** call so
downstream analysis can mask out (zero) noise entries.

This is a remake of `spacetypist`. The big change: instead of embedding+clustering
*every* cell-channel image, we first do a **cheap intensity-based pre-filter (GMM +
background subtraction)** to throw away obvious background, and only run the expensive
image embedding + VLM pipeline on cells that *might* carry signal.

---

## Pipeline overview

```
h5 protein counts
   │
   ▼
[1] GMM per protein  ──► Gemma picks the background peak ──► background threshold
   │
   ▼
[2] background subtraction ──► first-pass SIGNAL/NOISE matrix (intensity only)
   │
   ▼  (only "potential SIGNAL" cell-channels survive)
[3] square crop (bbox + 50% pad/side, exact µm→px)  →  [cell-stain + DAPI + outline]
   │
   ▼
[4] SubCell embedding ─► kNN (k=30) ─► attach matching-RNA evidence per
   │                                      neighbourhood ─► RAG: retrieve RNA-anchored
   │                                      SIGNAL exemplars ─► VLM on each medoid image
   │                                      (few-shot, references interleaved)
   ▼
[5] propagate medoid call to neighbours ──► final SIGNAL/NOISE matrix
   │
   ▼
[6] UMAP of SubCell embeddings, coloured SIGNAL vs NOISE
```

---

## Step 1 — Per-protein GMM + Gemma background-peak ID

- Input: raw protein counts from `aaran/dt/cell_feature_matrix.h5`
  (the `Antibody/Protein` feature block; ~29 markers).
- For **each protein** independently:
  - Fit a **Gaussian Mixture Model** on the per-cell intensity distribution
    (likely on `log1p` counts; k components, e.g. 2–3, chosen by BIC).
  - Render the distribution + fitted GMM peaks as a small plot/figure.
- **Gemma decides which peak is strictly background.** The agent is shown the
  histogram + GMM component summary (means, weights, variances) and returns the
  index of the background component.
- Output: per-protein **background threshold** = the intensity at which a
  non-background component first becomes more probable than the background
  component(s) (the responsibility crossing point), not merely the peak edge.

## Step 2 — Threshold → first SIGNAL/NOISE matrix

- Apply the per-protein threshold to each cell's intensity (raw counts are kept;
  no subtraction is performed — the threshold is the gate).
- First-pass call per cell × protein:
  - at/below threshold → **NOISE** (definitely background, skip image stage)
  - above threshold → **POTENTIAL_SIGNAL** (goes to image stage)
- Output: `gmm_calls.parquet` (cell × protein, NOISE / POTENTIAL_SIGNAL) +
  `gmm_thresholds.csv` per-protein threshold table.

## Step 3 — Cell crop (stain + DAPI, square box)

For each **potential-SIGNAL** cell-channel only, take a **single square crop** in
morphology-image pixel coordinates and use it for BOTH the SubCell embed and the
VLM (one shared frame → the drawn outline always aligns with the image):

- **Box** (`segment._square_box`): centred on the polygon bounding-box centre,
  side = `max(bbox_w, bbox_h) * (1 + 2*crop_pad_pct)` — i.e. `crop_pad_pct`
  (default 0.5) margin **on every side**, so the whole cell + a healthy margin
  is captured. The crop is **UNMASKED** (raw image pixels) so membrane staining
  just outside the nucleus-derived polygon is preserved; the polygon is kept only
  to draw a faint outline for the VLM.
- Build a 3-page TIF: **page0 = DAPI, page1 = protein, page2 = polygon-outline
  mask** (matching spacetypist's SubCell 2-channel [DAPI, protein] input).

### Coordinate scaling (critical — was a bug, now fixed)

Polygon vertices in `cell_boundaries.parquet` are in **microns**; they must map to
morphology-image **pixels**. The map is `pixel = micron / pixel_size`, isotropic,
using the exact `pixel_size` (0.2125 µm/px) read from `experiment.xenium`
(`data._pixel_size_um`).

> A previous version approximated the scale as `(img_dim - 1) / centroid.max()`,
> which is systematically too large (a centroid sits at a cell *centre*, ~half a
> cell + margin inside the image edge) and anisotropic (x, y solved separately).
> The resulting sub-cell drift **grew with distance from the origin**, so crops
> clipped part of the cell and the drawn outline was visibly offset from the
> stain. Two fixes landed together: (1) exact isotropic `pixel_size` scaling in
> `data.load_polygons`, and (2) `_square_box` now uses `(1 + 2*pad)` (it had been
> `(1 + pad)`, i.e. only half the intended margin per side). Verified on the smoke
> run: outlines sit tightly on the membrane stain with a full margin.

## Step 4 — SubCell embedding → kNN → RAG-augmented VLM per medoid

- Embed each crop with **SubCell** (2-channel ViT-MAE, reuse spacetypist's
  `embed.py` backbone + checkpoint `DNA-Protein_MAE-CellS-ProtS-Pool.pth`).
- Per protein: build **kNN graph, k=30** (default) on L2-normalised embeddings,
  then form covering neighbourhoods via greedy set cover.
- **Attach matching-RNA evidence** to every neighbourhood (`_attach_gene_evidence`
  in `pipeline.py`). Xenium measures the matching transcript for most markers
  (`data.PROTEIN_TO_GENE`, e.g. protein `CD8A` ↔ gene `CD8A`); per neighbourhood
  we compute `gene_count_medoid`, `gene_frac_pos`, `gene_mean`. This RNA is an
  **independent** readout of cell identity, not derived from the image.
- For each neighbourhood's **medoid image** (member with smallest total L2
  distance to the others), ask the **VLM**: SIGNAL or NOISE.
  - One VLM call per neighbourhood medoid → big reduction in VLM calls.

### Step 4c — RAG: RNA-anchored few-shot SIGNAL exemplars

Background vs signal is hard to judge from a single crop in isolation, so we give
the VLM **labelled reference images of confirmed real staining** for the same
marker — retrieved using the *independent* RNA evidence rather than the image.

- **Retrieve** (`_select_rag_exemplars`): per channel, rank neighbourhoods by
  `gene_frac_pos → n_members → gene_count_medoid` (descending), requiring the
  medoid to transcribe the matching gene (`gene_count_medoid ≥ rag_min_gene_count`).
  Take the top `rag_n_examples` (default 3) as confirmed-SIGNAL references. This
  favours large, fully RNA-positive neighbourhoods over noisy singletons.
- **Augment** (`_build_rag_blocks`): interleave the labelled exemplar images with
  the query crop into a single multi-image prompt (`run_blocks`), instructing the
  model to compare the query's inside-outline staining to the references.
- The exemplars are themselves confirmed SIGNAL, so they are **auto-labelled
  SIGNAL and never re-judged** against themselves.
- When a channel has no panel gene or no qualifying exemplar, the call falls back
  to the plain single-image prompt (`run_text_image`).
- Toggle with `config.rag_enabled` / `--no-rag`; count via `--rag-n-examples`.

### Step 4c (planned) — portable reference-bank RAG (dataset-independent)

The current RAG picks exemplars from **this dataset's own RNA**, so it only works
where matched transcripts exist. Planned evolution: use RNA **once, at build time**
to mint a shippable reference bank, so datasets **without RNA** can still retrieve.

- **Two roles, kept distinct.** Embeddings are the *retriever*; the VLM is the
  *generator*. The VLM is always augmented with **images**, never vectors.
- **Build (needs RNA, offline).** Per channel, select:
  - **SIGNAL** exemplars — protein and RNA agree high (high `gene_frac_pos`,
    medoid transcribes the gene, high intensity), and
  - **NOISE** exemplars — the contrastive opposite: **bright protein but
    RNA-negative** (`gene_frac_pos ≈ 0`) — the "looks stained but isn't real"
    cells that image-only models miss.
  Embed each with SubCell and write `reference_bank.npz` (float16 vectors +
  labels + channel + provenance) **plus small thumbnails** and a manifest
  (embedder id, checkpoint hash, `pixel_size`, crop/normalisation conventions,
  per-channel counts, build date).
- **Inference (no RNA needed).** Embed the query medoid → **cosine-retrieve** the
  nearest confirmed SIGNAL + NOISE exemplars *for that channel* → feed their
  **thumbnails** (labelled) into the same `_build_rag_blocks` multi-image prompt.
- **Portability guards.** Retrieval is **per channel**; at load, assert the query
  embedder / checkpoint hash / `pixel_size` / crop convention match the manifest
  (fail loud otherwise) — the bank must be built from the *fixed* crops so build-
  and inference-time normalisation agree.
- **Why contrastive.** Positive-only retrieval biases a NOISE query toward SIGNAL
  (its nearest positives are the least-dissimilar real signals); shipping matched
  NOISE anchors removes that bias and fixes the current positive-only gap.
- **Layout (planned).** New `reference_bank.py` (`build_bank` / `load_bank` /
  `retrieve`); `vlm.py` gains `rag_mode: static | dataset_rna | reference_bank`
  (current behaviour stays the default); A/B via the protein↔RNA correlation
  harness in `compare_gmm_otsu.ipynb`.
- **Later option.** If SubCell cosine retrieval is too coarse for SIGNAL-vs-NOISE,
  train a light metric-learning head on the RNA labels to make the retrieval
  space signal-aware (not needed for v1).

## Step 5 — Propagate

- Propagate each medoid's SIGNAL/NOISE call to every member of its neighbourhood.
- Combine with Step 2: anything already NOISE stays NOISE.
- Output: final `signal_noise_matrix.csv` (cell_id × protein, SIGNAL / NOISE),
  drop-in compatible with the clustering comparison notebook.

## Step 6 — Visualisation

- UMAP of the SubCell embeddings (per protein and/or global).
- Colour each point (image) by its final SIGNAL / NOISE call.
- Sanity check: signal and noise should separate in embedding space.

---

## Reuse from spacetypist

- `embed.py` — SubCell 2-channel backbone + checkpoint loading.
- false-colour / crop compositing helpers from `vlm.py`.
- VLM singleton (Gemma-4 / Claude) loading + JSON parsing.
- output schema: `signal_noise_matrix.csv` (cell × channel SIGNAL/NOISE).

## New vs spacetypist

- **GMM + Gemma background-peak pre-filter** (Steps 1–2) — new, cheap intensity gate
  before any imaging work.
- Crop is a **square box (bbox + 50% pad/side)** at the exact `pixel_size` scale,
  unmasked, with the cell polygon drawn as an outline for the VLM.
- kNN (k=30) on embeddings instead of Leiden clustering; VLM per **neighbourhood
  medoid**.
- **RNA-anchored RAG** (Step 4c) — matching-transcript evidence both enriches the
  VLM prompt *and* selects labelled few-shot SIGNAL exemplars, so the model judges
  each crop against confirmed real staining instead of in isolation.

---

## Resolved decisions

- [x] GMM components: fit 1..3 and pick best by BIC; fit on `log1p` counts.
- [x] Gemma is shown **both** the histogram image and a numeric component
      summary (means, weights, std).
- [x] Cell polygons come from `aaran/dt/cell_boundaries.parquet` (micron vertices
      scaled to morphology-image pixels).
- [x] kNN representative = neighbourhood **medoid** (member with smallest total
      L2 distance to the others), not a synthetic centroid.
- [x] Env: reuse the `gemma` micromamba env.
- [x] VLM model = `google/gemma-4-31b-it` (downloaded locally).
- [x] Threshold is gated **on the fly per protein** (flow-cytometry style): the
      GMM responsibility crossing point adapts to each marker's own
      distribution rather than a shared fixed quantile.
- [x] **RAG exemplars are chosen by independent RNA, not by the image** — the
      matching transcript (`PROTEIN_TO_GENE`) confirms a reference cell is truly
      positive, avoiding the circularity of picking references from the same
      embedding the VLM is trying to judge.
- [x] RAG defaults: `rag_n_examples=3`, `rag_min_gene_count=1`, ranked by
      `gene_frac_pos → n_members → gene_count_medoid`; exemplars auto-labelled
      SIGNAL and excluded from self-judging.
- [x] Channels without a panel gene (e.g. HLA-DR/CD74) **fall back to image-only**
      classification.

## Open questions / TODO

- [x] **Portable reference-bank RAG** (Step 4c): built in `reference_bank.py`
      (`build_bank` / `load_bank` / `retrieve`) with `bank_embedder ∈ {subcell,
      gemma}`; SIGNAL + contrastive NOISE exemplars, shipped thumbnails + manifest,
      selectable via `rag_mode=reference_bank`. Still to do: measure it (below).
- [ ] Loosen the NOISE exemplar filter per channel if some channels bank too few
      negatives (smoke: CD20 got 0 NOISE under `gene_frac_pos==0 & high intensity`).
- [ ] Try a `gemma`-embedder bank and compare retrieval quality vs SubCell.

---

## Systematic benchmark / ablation (to run once the pipeline settles)

The current comparisons are informal (the `report_v*` runs in `out_smoke/`). Once
the design stabilises, run a **controlled ablation**: change exactly one factor at
a time, hold everything else fixed (same cells, crops, VLM, seed), and score every
variant with the **same objective, label-light metric**.

**Primary metric — protein↔RNA agreement.** The matched transcript
(`data.PROTEIN_TO_GENE`) is an *independent* readout of cell identity, so "do this
variant's SIGNAL/NOISE calls agree better with the matched RNA?" is a clean winner
test that needs no manual labels and can't be gamed by over-splitting clusters.
Harness already exists in `compare_gmm_otsu.ipynb` (Spearman ρ per marker, mean Δρ
vs a baseline). Secondary: downstream cluster quality (silhouette / RNA-defined
η²) on the denoised matrix.

**Factors to ablate (one at a time):**

| axis | variants |
| --- | --- |
| RAG mode | none · static (RNA-anchored SIGNAL) · reference_bank (SIGNAL+NOISE) |
| bank embedder | SubCell · Gemma vision tokens |
| exemplar count | `bank_k_signal` / `bank_k_noise` (e.g. 1–4 each) |
| GMM pre-filter | agent (VLM peak) · heuristic (lowest-mean) · keep-prob sweep |
| crop pad | `crop_pad_pct` (0.25 · 0.5 · 1.0) |
| VLM | Gemma-4 · Claude |

**Protocol.** Run each variant on the **same fixed smoke subset** (3k cells,
`subset_seed=0`), keep its `centroid_calls_<variant>.parquet` + `report_<variant>.html`,
and collect all variants into one table of {mean ρ, Δρ vs raw, %SIGNAL, VLM calls,
wall-clock}. A/B = the pairwise case of this (e.g. static vs reference_bank). Ship
the ablation table + the winning config as the recommended default.

## Proposed package layout

```
aaran/
├── design.md
├── config.py          # paths, model IDs, k=30, gmm components, crop_pad_pct=0.5
├── gmm.py             # Step 1–2: per-protein GMM, Gemma background peak, thresholds
├── segment.py         # Step 3: square crop (bbox + 50% pad/side), stain+DAPI+outline
├── data.py            # loaders; load_polygons (exact µm→px), _pixel_size_um
├── embed.py           # Step 4a: SubCell embedding (port from spacetypist)
├── knn.py             # Step 4b: kNN k=30, neighbourhood medoid selection
├── vlm.py             # Step 4c: Gemma/Claude SIGNAL/NOISE; RNA-anchored RAG
│                      #          exemplar retrieval + multi-image prompting
├── reference_bank.py  # (planned) build/load/retrieve portable exemplar bank
├── propagate.py       # Step 5: propagate + final matrix
├── visualize.py       # Step 6: UMAP coloured SIGNAL/NOISE
└── pipeline.py        # end-to-end runner; _attach_gene_evidence adds the
                       # matching-RNA stats RAG retrieves against
```

RAG is not a separate module today: retrieval + few-shot prompting live in `vlm.py`
(`_select_rag_exemplars`, `_build_rag_blocks`, `run_blocks`), and the RNA evidence
it retrieves against is attached in `pipeline.py` (`_attach_gene_evidence`). The
planned portable reference-bank RAG adds `reference_bank.py` and a `rag_mode` flag.




New angle:
cluster using RNA, subset for only highly confident cells (eg high RNA counts), and train cell type classifier from protein signal
