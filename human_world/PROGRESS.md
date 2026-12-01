# Human World Model (HWM) — a JEPA over cells

**Goal.** Learn a world model of human biology: a Joint-Embedding Predictive Architecture that
predicts the **latent embedding of a target cell** from a **context set of other cells drawn from
the same organ and the same body (donor)**. If the model works, the learned cell encoder should
carry organ-, donor-, and cell-state structure without ever being trained on a label, and the
predictor should encode "what kinds of cells are compatible with this tissue in this body".

Status: **design / data-prep stage.** Nothing trained yet.

---

## 1. Data

Three files in `dt/`. The two Tabula Sapiens files are **not** two datasets — they are the same
experiment with different ambient-removal applied, and the cellxgene one is primary. `wells_2025` is
genuinely independent, and for the aging arm it is the *better* dataset (see §2).

### `tabula_sapiens_v2_cellxgene.h5ad` (45 GB) — the annotated reference

Downloaded from CZ CELLxGENE ("Tabula Sapiens - All Cells", dataset version
`1c88f927-bcbb-4bb1-9881-281842945a2d`).

| property | value |
|---|---|
| cells | 1,136,218 (444,116 published in 2022 / TS1; 692,102 new) |
| genes | 60,606 (all biotypes incl. ERCC) |
| `X` | CSR float32, **normalized**; `raw/X` holds counts; `layers/` has `decontXcounts`, `scale_data` |
| `obsm` | `X_scvi` (50-d), `X_pca` (50-d), 4 UMAPs — **precomputed, a real head start** |
| donors | **24** |
| samples | 658 |
| tissues | 28 (`tissue_in_publication`) |
| **cell types** | **180** (`cell_type`, ontology-backed) + `broad_cell_class`, `compartment` (7) |
| **age** | `development_stage`, 22–74 y |
| sex | female 656,090 / male 480,128 |
| ethnicity | unknown 560,940 / Asian 347,074 / Hispanic or Latin 228,204 |
| disease | `normal` for **100%** of cells |
| assay | 10x 3' v3 (1,025,717), 10x 5' v2 (67,331), Smart-seq2 (41,501), Smart-seq3 (1,669) |
| QC | `pct_counts_mt`, `pct_counts_ercc`, `total_counts_mt` present |

### `tabula_sapiens_v2_cellbender.h5ad` (7.1 GB) — a CellBender re-processing of a subset

3,151,505 barcodes × 36,601 genes, CSR int32 CellBender-denoised counts, 311 samples, 19 donors,
34 raw tissue labels, no `obsm`, no annotation. The large barcode count is **not** extra cells —
see below.

### `wells_2025.h5ad` (12.7 GB) — the immune aging atlas

"Immune aging project - all cells", Nat Immunol 2025 (doi 10.1038/s41590-025-02241-4), via CELLxGENE.

| property | value |
|---|---|
| cells | 1,281,499 |
| genes | 35,475 (ENSG ids; **35,451 shared with Tabula Sapiens**) |
| `X` | normalized float32; `raw/X` holds counts; `obsm` has `X_umap` only |
| donors | **24, in two cohorts of 12** — Columbia University (exact ages) and Wellcome Sanger (binned) |
| **age** | **20–75, evenly spread**: 9 donors <35, 6 in 40–60, 7 >60 |
| tissues | 14 sites, immune-focused |
| cell types | 31 (fine-grained T/B subsets) + `Gross_annotation` with 6 classes |
| **compartment** | **immune only** — b_cell, mast_cell, myeloid, nk_ilc, progenitor, t_cell |
| disease | `normal` for 100% |
| **extra covariates** | **CMV status** (17 donors positive / 7 negative), smoking, BMI, cause of death |

Coverage: **23 of 24 donors have ≥5 tissues; 18 donors have blood plus ≥3 other tissues** (all 12
Columbia donors and 6 of 12 Sanger). Tissues: thoracic / mesenteric / inguinal lymph node, spleen,
bone marrow, lung, blood, jejunal epithelium, jejunum lamina propria, epithelial lining fluid, liver,
colonic epithelium, colon lamina propria, skin.

**Overlap with Tabula Sapiens:** ~9 shared sites (blood, lung, spleen, bone marrow, liver, skin,
lymph node, colon↔Large_Intestine, jejunum↔Small_Intestine). Gene spaces are effectively identical.
Cell-type vocabularies are **not** — only 10 of 31 labels match exactly, because wells uses fine
subsets (memory / naive / effector) where TS uses coarse ones. Harmonize via `Gross_annotation`
(6 classes) or ontology ancestry before any cross-dataset comparison.

### The relationship between the two files — measured, not assumed

**They are the same underlying data, differently denoised.** Verified three ways:

1. **Same cells.** `obs['_index']` is `<sample_id>_<barcode>` in both. Intersecting cellbender against
   the cellxgene **10X** cells (Smart-seq cells have plate-well indices and cannot match) gives
   **1,037,960 exact matches = 95.0% of cellxgene's 10X cells.**
2. **Same libraries, different ambient removal.** cellxgene used **decontX** (`obs.ambient_removal ==
   "decontx"` for all 1,093,048 10X cells); the other file used **CellBender**. On matched cells the
   count vectors correlate 0.80–0.99. CellBender is far more aggressive — a representative cell goes
   3,560 → 2,680 detected genes and 13,560 → 11,483 counts, whereas decontX moves it to 3,556 /
   13,505, i.e. barely at all. cellxgene `raw/X` is essentially raw CellRanger counts.
3. **The 2.11 M non-joining cellbender cells are rejected barcodes, not extra biology.** No sample
   joins at more than 90%; the per-sample join rate is spread across 0–90% with a median near 35%.
   That is the signature of per-cell QC filtering inside every sample, not of missing samples. The
   QC stats confirm it:

   | | median counts | median genes | <200 genes |
   |---|---|---|---|
   | joined (in the release) | 5,872 | 1,894 | 0.5% |
   | **not joined** | **472** | **127** | **59.3%** |

   Only 408,829 of the 2.11 M pass even a lenient filter (≥1,000 counts & ≥500 genes) — and those
   were still rejected by the Tabula Sapiens pipeline, plausibly as doublets. 35 samples (311,417
   cells) are absent from the release entirely.

Also: the cellbender file **lacks 5 donors** present in cellxgene (TSP3, TSP4, TSP5, TSP13, TSP19 —
the Smart-seq-only donors) and contains no Smart-seq cells at all.

### Consequence: cellxgene is the single source of truth

**The usable dataset is ~1.14 M cells / 24 donors, not 3.15 M / 19.** The cellbender file is not a
larger dataset; it is an alternative ambient-removal of a subset. It is still worth keeping for two
narrow purposes:

- a **robustness check** — do conclusions hold under CellBender instead of decontX on the shared 1.04 M?
- an optional **denoising swap**, if CellBender's more aggressive ambient removal turns out to help.

Its extra cells should **not** be treated as free self-supervised training data. They are mostly
empty and ambient-dominated droplets, and training a predictive model on them would teach it the
structure of ambient RNA.

Gene spaces differ (36,601 vs 60,606; 35,435 shared) — intersect on `ensembl_id`. cellbender's
`var/_index` is gene symbols with ensembl in `var/gene_ids`; cellxgene's `var/_index` is ensembl
directly, with symbols in `var/feature_name`.

### Remaining data gaps

1. **`tissue_in_publication` (28 labels) is the clean tissue vocabulary** — use it. The cellbender
   file's 34 raw labels are only needed if that file is used at all.
2. **QC is already done** in the cellxgene release, which removes a whole preprocessing stage.
3. **Donor is confounded with batch/sample** in both. Any "predicts the donor" result is partly a
   batch effect. Control for it, don't celebrate it (see §6).
4. **Smart-seq vs 10X mixing**: 43,170 Smart-seq cells (5 donors are Smart-seq-only) have very
   different count distributions and no ambient removal. Decide whether to include them.

## 2. What this buys us — and what it doesn't

**The constraint that shapes every claim below.** Body-level context is only as strong as the number
of bodies with several organs sampled. Per-donor coverage in the annotated file (organs with ≥500 cells):

| age | donors | organs each | note |
|---|---|---|---|
| 45, 56, 59, 60, 61 | TSP21, TSP27, TSP14, TSP25, TSP2 | 14–20 | the multi-organ core, 834 k cells |
| 59, 69 | TSP1, TSP7 | 5 | usable for body-level work |
| 22–42 | TSP13, TSP30, TSP10, TSP19, TSP26, TSP9, TSP4, TSP5, TSP11 | 0–3 | **every young donor** |
| 46–74 | TSP15, TSP28, TSP20, TSP8, TSP3, TSP17, TSP6, TSP12 | 1–2 | |

So the **organ** half of the premise is data-rich (3.1 M cells, 28–30 organs, most organs seen in
3–6 donors) while the **body** half has an effective n of **seven**. Leave-one-donor-out on any
body-level claim means 7 folds with wide intervals. Body-level findings here are descriptive and
hypothesis-generating; they are not personalized prediction.

### On aging specifically — and why `wells_2025` should be the *primary* aging dataset

Age is exactly the right kind of variable for this model: it is **systemic**, affecting every organ in
one body, which is what body-level context is supposed to capture. But Tabula Sapiens cannot carry
the aging question on its own:

- Age is a donor-level label, so **n = 24 donors, not 1.1 M cells**. Cell count buys no power.
- **The 7 TS multi-organ donors span 45–69, six of them 45–61.** Every TS donor under 45 has 0–3
  organs; TSP13 (22 y) has 461 cells. There is **no young multi-organ body** to contrast against.
- Age is confounded with donor ≡ batch ≡ sex ≡ ethnicity ≡ organ coverage across only 24 donors.

`wells_2025` fixes precisely these problems, so the natural division of labour is the reverse of
calling it "validation":

| | Tabula Sapiens | wells_2025 |
|---|---|---|
| bodies usable for body-level work | 7 | **23 (≥5 tissues)** |
| bodies with blood + ≥3 other tissues | 7 | **18** |
| age range of those bodies | 45–69, clustered | **20–75, evenly spread** |
| independent cohorts | 1 | **2 (Columbia 12, Sanger 12)** |
| compartments | immune, epithelial, stromal, endothelial | **immune only** |
| organs | 28 | 14 sites |

So they are complementary along a **different axis than discovery/validation**:

- **`wells_2025` = depth in age and donors, narrow in cell type.** It is where the question *"does
  blood predict immune aging in solid tissues?"* can actually be fitted and cross-validated. Use it
  as the **primary** dataset for the aging arm.
- **Tabula Sapiens = breadth in organ and compartment, poor in age structure.** Use it to ask whether
  immune-derived aging signal extends to the epithelial, stromal and endothelial compartments that
  wells lacks entirely, and for the organ-imprinting and hierarchy work.

**The two cohorts give free independent validation.** Columbia (12 donors, exact ages, all with blood)
and Sanger (12 donors, binned ages, 6 with blood) were collected separately. Train on one, test on the
other, both directions. That is a stronger validation design than anything internal to a single atlas.

**Confounders that must be controlled, in priority order:**

1. **CMV status — the serious one.** 17 donors positive, 7 negative. CMV drives memory inflation and
   CD8 TEMRA expansion, i.e. the canonical "immune aging" phenotype. *A blood-predicts-age model may
   in fact be a blood-predicts-CMV model.* This dataset makes it controllable, because CMV is not
   confounded with age here — young donors include both positive (694B, D512, D520, D523) and
   negative (759B, 768B, D543), as do old (D529, D533, D570 positive; D528 negative). Stratify or
   regress it out, and report age performance within CMV strata.
2. **Cohort ≡ age encoding ≡ tissue panel.** Columbia has exact ages, Sanger binned; they also sampled
   different tissue sets. Never pool naively — use cohort as the validation split instead.
3. **Smoking**, 293,465 cells from current smokers, acts specifically on lung immune cells: a
   tissue-specific confounder for any lung result.
4. **n is still 18 bodies** for blood-based models. Leave-one-donor-out with 18 folds; report
   intervals, not point estimates.

**What "organ aging" can and cannot mean here.** Because wells is immune-only, a tissue's inferred
"age" is the age of its *resident immune population*, not of its parenchyma. That is still a real and
interesting quantity — immune aging is known to be tissue-specific — but it is not hepatocyte or
epithelial aging, and it should not be written up as such. Extending beyond immune requires TS, where
the age structure is weak. Say this limitation up front rather than letting a reader assume otherwise.

### What the cell → organ → body hierarchy specifically buys

**The enabling fact: shared cell types.** The hierarchy is only exploitable because many cell types
appear in most organs and most bodies. Counting types with ≥50 cells in an organ:

| cell type | organs | cells |
|---|---|---|
| macrophage | 26 | 69,072 |
| CD8-positive, alpha-beta T cell | 26 | 76,277 |
| CD4-positive, alpha-beta T cell | 24 | 97,130 |
| B cell | 21 | 114,495 |
| neutrophil | 21 | 69,539 |
| natural killer cell | 21 | 14,231 |
| plasma cell | 19 | 27,349 |
| monocyte | 18 | 25,753 |
| endothelial cell | 17 | 33,703 |
| fibroblast | 16 | 83,338 |

**15 cell types appear in ≥10 organs, covering 661,829 cells — 58% of the dataset.** By compartment:
Immune 592,319 cells across all 28 organs, Endothelium 73,198 across 26, Stromal 232,684 across 24,
Epithelium 228,043 across 22 (but epithelial *identity* is organ-specific, so epithelium carries
organ identity while immune/stromal/endothelial carry the cross-organ comparison).

This matters because without shared cell types, "organ" and "body" would be hopelessly confounded
with *which cell types are present*. The shared types let you **hold cell type constant and vary
organ or body independently** — a genuine 3-way crossed design: 15 types × 28 organs × 24 bodies.

What that design makes answerable:

1. **Variance decomposition — the foundational deliverable.** Write a cell's state as
   type + organ + body + interactions. For a macrophage seen in 26 organs across 7 multi-organ
   bodies, how much of its state is *macrophage-ness*, how much *liver-ness*, how much
   *this-person-ness*? The JEPA gives the predictive version of this: information gain from each
   context level, measured in nats. **Here the ablation is the result**, which is a comfortable
   position to be in — it turns "bodies differ" from a vague claim into a number.
2. **Organ imprinting strength.** Hold cell type constant, vary organ: how far does a macrophage move
   from generic-macrophage in liver versus blood versus lung? Produces a *quantitative ranking of
   organs by how strongly they reprogram the cells that arrive in them*. Needs only organ-level
   context, so it works before any body-level claim is established.
3. **Systemic tone — does the individual show up in every organ?** Hold cell type *and* organ
   constant, vary donor. If TSP14's CD8 T cells are distinctive in lymph node, are they distinctive
   in lung too? A positive answer is the core evidence that "body" is a real level and not a batch
   label. This is the make-or-break test for the project's premise.
4. **Blood as a proxy for solid organs — the translational headline.** All seven multi-organ donors
   (TSP25/20 organs, TSP14/17, TSP2/14, TSP21/14, TSP27/14, TSP1/5, TSP7/5) have ≥200 blood cells.
   So the question "how much does an individual's blood tell you about their solid organs, per organ"
   is askable on the *complete* multi-organ cohort. This is the liquid-biopsy logic, and it is the
   single most translatable thing the dataset supports. **Recommended as the priority target.**
5. **Composition versus state.** Do bodies differ by *which* cells they have or by *what state* those
   cells are in? The hierarchy separates these cleanly. Usable because only **0.4% of 10X cells**
   come from FACS-sorted/enriched samples — the sorting is essentially confined to the Smart-seq
   plates. Caveat: proportions in dissociated scRNA-seq still reflect dissociation efficiency
   (neutrophils, adipocytes and neurons are notoriously lost), so composition is about protocol-matched
   comparison across bodies, never absolute tissue composition.
6. **Hierarchical anomaly detection.** Surprise at three levels is three different biologies: a cell
   odd for its type, an organ odd for that organ across bodies, a body odd overall.

### Tier 1 — holds up even if the model is only mediocre

- **Atlas QC by predictive surprise.** A predictive model yields a per-cell score `‖z − ẑ‖`: cells its
  organ context cannot account for. Expect enrichment for doublets, residual ambient RNA, stressed
  and dying cells — and, in the tail, genuine rarities. This needs only a reliable *ranking*, not a
  calibrated prediction, so it survives a weak model. Self-validating against known doublet/MT
  signatures, and a direct check on what CellBender left behind.
- **Context-conditional cell embeddings.** scGPT/Geneformer-style models embed each cell in isolation.
  Here the encoder is trained so that a cell is predictable from its milieu, giving embeddings with
  the organ prior built in rather than bolted on at annotation time.

### Tier 2 — the actual scientific payoff, if the model works

- **A cross-organ coupling map of the human body.** How much does seeing organ A in body D improve
  prediction of organ B in body D, beyond seeing organ B in general? That is a ~20×20 matrix,
  averaged over the 7 multi-organ donors. It answers: *which organs carry information about which
  other organs within one person.* The result needs the improvement matrix to be stable, not the
  predictor to be excellent. Multi-organ same-body atlases are new, so this map does not yet exist.
- **Variance decomposition: systemic vs organ-intrinsic.** Which programs track the individual across
  all their organs (immune tone, sex, age, genotype) versus being pinned by organ identity. The
  body-context ablation measures this directly.
- **Predict an unmeasured organ from a measured one.** The concrete form of the world-model claim:
  condition on blood, ask for liver. At n=7 this is a proof of concept, not a clinical tool, but it
  is the demo that makes the framing real.
- **A healthy reference for scoring disease data.** Once trained on non-diseased tissue, the same
  surprise score applied to an external disease dataset measures deviation from healthy expectation —
  without that dataset ever being in training.

### Tier 3 — speculative, flag as such

- Composition prediction ("which cell types should be here that we didn't capture").
- Counterfactual organ swap: hold the body context, change the organ tag, see where `ẑ` lands.

### What this cannot do — worth saying out loud before anyone asks

- **It is not a perturbation model.** No perturbations and no time course exist in this data. It
  cannot predict knockouts or drug response. Resist any "virtual cell" framing.
- **No spatial or niche biology.** This is dissociated scRNA-seq: "context" is the organ's cell
  *ensemble*, not physical neighbours. No ligand–receptor or niche claims are supportable.
- **No disease axis.** Confirmed: `disease == "normal"` for 100% of cells. The model defines healthy
  expectation; it cannot predict pathology, only deviation from health.
- **Not personalized medicine.** Nineteen donors, five to seven of them multi-organ.
- **"Knows the body" may mean "knows the library prep."** Donor ≡ sample ≡ batch (see §6).

### The honest failure mode

Context may add nothing beyond the organ label, which is already metadata. Then the result is
"cell state in a healthy atlas is organ-determined and individual-invariant" — a real and publishable
negative. The body-context ablation in Phase 4 is what decides this, and it should be run early.

## 3. Model sketch (to be refined — see open questions)

```
   context cells (same organ, same donor)  ──► [encoder θ] ──► context tokens
   context cells (same donor, other organs) ─►                       │
                                                                     ▼
                              query token  ────────────────► [predictor] ──► ẑ_target
                     (target's metadata + a random "cue" subset of its genes)
                                                                     ▲
   target cell ───────────────────────────► [encoder θ̄, EMA] ──► z_target
```

- **Encoder** `f_θ`: gene-expression vector → latent. Start with an MLP over log1p-CP10k HVGs;
  optionally upgrade to a gene-set transformer later.
- **Target encoder** `f_θ̄`: EMA of `f_θ`, stop-gradient — the standard JEPA anti-collapse device.
- **Predictor** `g_φ`: a small transformer over {context tokens} ∪ {query token} → `ẑ_target`.
- **Hierarchy**: context tokens are tagged organ-level vs body-level so the model can learn both
  "what this organ contains" and "what this body is like".

### The central design problem

If the query token only says *"predict a cell from Lung in TSP14"*, the loss-optimal answer is the
**conditional mean of that tissue** — a trivial solution that will look like it works. Two fixes,
and the plan is to use both:

- **Masked-cell query.** Give the predictor a random subset of the target cell's own genes (the
  "cue"), and ask it to predict the latent of the *full* cell. Analogous to I-JEPA's positional
  target blocks: the query identifies *which* cell without revealing it.
- **Hard-negative objective + eval.** Score against other cells **from the same (donor, tissue)**,
  not random cells. Predicting the tissue mean must fail this test by construction.

---

## 4. Evaluation plan (designed before training, on purpose)

**Primary metric.** Same-(donor,tissue) hard-negative retrieval: rank the true target's `z` against
K other held-out cells from the same sample, using `ẑ`. Report recall@1/@5/@10 and mean rank.

**Mandatory baselines** — the model must beat all of these or it has learned nothing:

| baseline | what it tests |
|---|---|
| predict the sample mean latent | the trivial solution |
| predict the tissue mean latent | coarse organ identity only |
| kNN in raw cue-gene space | is the JEPA better than lookup? |
| linear map cue-genes → latent | is the predictor doing anything nonlinear? |
| scVI / PCA latent of the cue genes | standard representation-learning baseline |

**Generalization splits** (the actual "world model" claim):
- *held-out cells* — random cells within seen samples (easy).
- *held-out (donor, tissue)* — organ seen in other bodies, this body's version unseen.
- *held-out donor* — an entire unseen body (hardest, and the honest test).

**Downstream probes** (once annotations are joined): cell-type linear probe & kNN accuracy,
organ classification, donor classification (should be *low* after batch control), and tissue
composition prediction from a body-level context.

---

### External comparators and published benchmarks

There is **no off-the-shelf benchmark for the core claim** — "predict a cell from its organ/body
context" is not an established task, so the baseline ladder in §4 has to be built here. But every
*arm* of the project has published comparators, and several are directly runnable.

**Aging arm — the most directly benchmarkable, with hard numbers to beat.**

| comparator | setup | result |
|---|---|---|
| [PBMC scRNA-seq aging clocks](https://www.science.org/doi/10.1126/sciadv.abq7599) (Sci Adv) | >1 M blood cells, **508 donors**, elastic net | best cell type **MAE 8–10 y, r ≈ 0.5** |
| [scAgeClock](https://www.nature.com/articles/s41514-026-00379-5) (npj Aging) | 10 M cells, 44 tissues, 400+ cell types | benchmarks vs elastic net, XGBoost, CatBoost, MLP |
| [Oh et al.](https://www.nature.com/articles/s41586-023-06802-1) (Nature 2023) | organ-specific **plasma proteomic** clocks | the conceptual precedent for "organ age gap" |

Two things to take from this. First, **bootstrapped-pseudobulk clocks substantially outperform
single-cell clocks** (reported correlations near 0.8 vs much lower) — so pseudobulk is the strong
baseline, not a weak one, and Phase 6 is right to run it first. Second, **those clocks use 508 donors
against our 18**: n is the binding constraint here, not method sophistication. Beating MAE 8–10 y is
not the goal; showing *blood predicts tissue-specific* aging structure is.

**Representation arm — the published result is that simple baselines usually win.**
Multiple systematic evaluations
([Genome Biology 2025](https://genomebiology.biomedcentral.com/articles/10.1186/s13059-025-03574-x),
[bioRxiv](https://www.biorxiv.org/content/10.1101/2023.10.16.561085v2.full),
["one PCA still rules them all"](https://arxiv.org/pdf/2410.13956)) find that zero-shot Geneformer and
scGPT embeddings **underperform an HVG baseline** and fail to beat scVI or Harmony on cell-type
separation and batch removal. So the mandatory comparators are the boring ones: **HVG + PCA, scVI
(already precomputed in the TS file), Harmony** — not the foundation models. This lines up exactly
with the kronos-jepa lesson in §7.

**Body/donor level — the two nearest published methods, and both must be compared against.**
- **[MrVI](https://www.nature.com/articles/s41592-025-02808-x)** (Nature Methods 2025) — deep
  generative model of *sample-level* heterogeneity at single-cell resolution; explicitly disentangles
  donor from cell-type variation. This is the closest thing to the "body" level of our model.
  **Already available as `scvi.external.MRVI` in the installed scvi-tools 1.4.2.**
- **[scPoli](https://www.nature.com/articles/s41592-023-02035-2)** (Nature Methods 2023) — learns
  representations for cells *and* condition covariates, i.e. a sample/donor embedding. Direct
  comparator for any "body embedding" claim.

**Organ imprinting — the direct precedent.**
[Domínguez Conde et al., Science 2022](https://www.science.org/doi/10.1126/science.abl5197), the
cross-tissue immune atlas: ~360,000 cells, 16 tissues, 12 donors. They found macrophages broadly
similar across tissues while memory T cells show strong tissue-specific features. **Our organ-imprinting
ranking should reproduce that qualitative pattern** — a cheap and meaningful sanity check. Their
**CellTypist** tool also solves our cell-type harmonization problem (only 10 of 31 wells labels match
TS exactly).

**Metric panels to borrow rather than invent:** scIB / scIB-metrics for batch-vs-bio trade-off, and
openproblems.bio task definitions for label projection and dimensionality reduction.

### A caveat on what counts as independent

`wells_2025`'s Sanger donor IDs (582C, 621B, 637C, 640C, …) follow the same naming scheme as the
Domínguez Conde cross-tissue immune atlas, and both studies combine Columbia (D-prefixed) and
Sanger/Cambridge donors. **`wells_2025` is plausibly an extension of that same consortium and may
share donors with it** — so Domínguez Conde would *not* be independent validation for a wells-trained
model. Verify donor overlap directly before treating it as external.

**Tabula Sapiens, by contrast, is genuinely independent** — a different consortium with its own TSP
donors. That makes the Phase 6 cross-dataset transfer to TS the real external validation, which is a
good reason to keep it in scope.

### Environment status for benchmarking

Installed in the `jepa` env: `scvi-tools 1.4.2` (**includes MRVI**), `scanpy 1.11.5`,
`scikit-learn 1.9.0`, `torch 2.13.0+cu130`, `anndata 0.12.19`.
Missing and needed: `celltypist`, `scib` / `scib-metrics`, `harmonypy`, `decoupler`.

---

## 5. TODO

### Phase 0 — scaffolding
- [ ] Create `scripts/` layout (`config.py`, `prep.py`, `data.py`, `models/`, `train.py`, `eval.py`)
- [ ] Pin an env (`environment.yml`); the existing `jepa` micromamba env has torch 2.13.0+cu130,
      CUDA visible, 3× H100 NVL (94 GB each), anndata 0.12.19, scanpy 1.11.5
- [ ] `.gitignore` for `dt/`, `out/`, checkpoints

### Phase 1 — data preparation
- [ ] Work from the cellxgene file. Subset to the 24 donors / 28 `tissue_in_publication` organs;
      decide on Smart-seq inclusion (43,170 cells, 5 donors are Smart-seq-only, no ambient removal)
- [ ] Choose the cell representation: start from the precomputed `X_scvi` (50-d, batch-corrected) as
      the v0 encoder input/target — free, derisks the first run — with an HVG path as the upgrade
- [ ] If using genes rather than scVI: HVGs from `raw/X` (~2–4k, computed **per tissue then unioned**
      so rare-organ genes survive), CP10k + log1p, written as a random-access `float16` memmap
- [ ] Build the index: `cell_idx → (donor, organ, sample_id, cell_type, age, sex)` plus inverted
      lists for fast context sampling (`(donor,organ) → idx[]`, `donor → idx[]`)
- [ ] Define and freeze the three splits from §4; save split assignments to disk
- [ ] Note for the held-out-donor split: only TSP21/TSP27/TSP14/TSP25/TSP2 (14–20 organs) and
      TSP7/TSP1 (5 organs) support body-level evaluation, so leave-one-donor-out has 7 usable folds.
      Single-organ donors still serve as training data and as organ-level test cells
- [ ] Stratify splits so age is not accidentally confounded with the split boundary
- [ ] *Optional, only if CellBender denoising is wanted:* join the cellbender file on `obs['_index']`
      (1,037,960 cells) and intersect genes on `ensembl_id` (35,435 shared). Treat as a robustness
      arm, not as added data — its 2.11 M unjoined barcodes are rejected/ambient droplets

### Phase 2 — baselines first
- [ ] `pip install celltypist scib-metrics harmonypy decoupler` into the `jepa` env
- [ ] Implement the hard-negative retrieval evaluator
- [ ] Run every baseline in §4 and record the numbers **before** training anything
- [ ] Add the published comparators from §4: HVG+PCA, scVI, Harmony for representation; **MrVI**
      (`scvi.external.MRVI`, already installed) and scPoli for the donor/body level
- [ ] Borrow the scIB metric panel rather than inventing one
- [ ] Sanity check: confirm the sample-mean baseline is strong on random negatives and weak on
      same-sample negatives — this validates that the metric can detect the trivial solution

### Phase 3 — model v0
- [ ] Cell encoder (MLP), EMA target encoder, transformer predictor
- [ ] Context sampler: N_organ cells from same (donor,tissue) + N_body cells from same donor,
      other tissues; with organ/body type embeddings
- [ ] Masked-cell query: random gene-cue masking of the target
- [ ] Loss: latent prediction (smooth-L1 or cosine) **plus** an in-batch InfoNCE term over
      same-sample negatives. Log both separately
- [ ] Collapse monitors logged every epoch: latent std per dim, effective rank, off-diagonal
      covariance, and paired-vs-**same-sample**-unpaired similarity gap
- [ ] Smoke-test end to end on ~50k cells / 2 epochs before any full run

### Phase 4 — training and analysis
- [ ] Full training run; log to `out/logs/`
- [ ] Evaluate on all three splits vs all baselines; write `out/benchmark_summary.csv`
- [ ] Ablations: no body context / no organ context / no gene cue / no EMA / MSE-only loss
- [ ] Attention or attribution analysis: which context cells does the predictor actually use?
      (Does it attend to cells of the same type as the target?)
- [ ] UMAP of the learned latent coloured by tissue, donor and (once joined) cell type

### Phase 5 — the world-model claims worth testing
- [ ] *Counterfactual organ*: keep the body context, swap the organ tag — does `ẑ` move toward the
      new organ's manifold?
- [ ] *Unseen body*: performance on held-out donors vs seen donors (generalization gap)
- [ ] *Composition*: can a body-level context predict which cell types are present in an organ?
- [ ] *Cross-organ coupling map*: for each ordered organ pair (A→B) within a donor, measure the gain
      in predicting B from having seen A, over the no-body-context baseline. Average over the
      multi-organ donors (n=7), leave-one-donor-out. This is the headline deliverable of §2 Tier 2
- [ ] *Predictive surprise*: export `‖z − ẑ‖` per cell; check enrichment for doublet/MT/ambient
      signatures, then inspect the unexplained tail for real rare populations
- [ ] *Variance decomposition*: split latent variance into cell-type, organ, body and residual,
      restricted to the 15 cell types present in ≥10 organs (661,829 cells)
- [ ] *Organ imprinting strength*: hold cell type constant, rank the 28 organs by how far they move a
      cell from its generic cross-organ centroid
- [ ] *Blood as proxy* (priority): predict solid-organ cells from blood context only, per organ, over
      the 7 multi-organ donors — all of which have blood. Report a per-organ predictability ranking
- [ ] *Composition vs state*: decompose donor-to-donor difference into composition shift and
      state shift. 10X only (Smart-seq plates are FACS-sorted); report as protocol-matched, not absolute
- [ ] *External disease data*: score an out-of-distribution diseased dataset against the healthy
      model and check that deviation tracks pathology (stretch goal)
*(The aging arm now runs primarily on `wells_2025` — see Phase 6.)*
- [ ] *Age vs batch* on TS: check whether the body-context gain concentrates in age-associated
      programs — evidence that body context carries systemic biology rather than library prep

### Phase 6 — the aging arm (primary dataset: `wells_2025`)
- [ ] Harmonize `wells_2025` cell types to Tabula Sapiens via `Gross_annotation` (6 classes) or
      ontology ancestry; intersect genes on ENSG (35,451 shared — effectively complete)
- [ ] **Baseline before modelling**: predict donor age from *blood* alone using (a) cell-type
      composition, (b) mean expression per cell type, (c) a **bootstrapped-pseudobulk elastic net** —
      the literature says pseudobulk clocks beat single-cell ones, so this is a strong baseline, not a
      weak one. Leave-one-donor-out over the 18 blood donors. Any JEPA result must beat these
- [ ] Contextualize against published clocks (MAE 8–10 y, r≈0.5 at n=508 donors) — with n=18 the goal
      is tissue-specific aging *structure*, not competitive MAE. State this before reporting numbers
- [ ] Verify whether wells_2025 donors overlap the Domínguez Conde cross-tissue atlas (see §4) before
      calling anything external validation
- [ ] **Blood → tissue aging**: condition on a donor's blood context, predict cells in their solid
      tissues; measure predictive gain per tissue over a no-body-context baseline. This is the
      headline experiment
- [ ] **Per-tissue age gap**: infer an age per tissue per donor, then test whether some tissues read
      consistently older than chronological age, and whether blood predicts that gap
- [ ] **Cross-cohort validation**: train on Columbia (12 donors, exact ages), test on Sanger
      (12 donors, binned), then reverse. Report both directions
- [ ] **CMV control** (mandatory, not optional): repeat every age result stratified by CMV status
      (17 positive / 7 negative) and with CMV regressed out. If age performance vanishes within
      strata, the model was reading CMV — report that plainly
- [ ] Smoking control for any lung-specific result (293,465 current-smoker cells)
- [ ] **Cross-dataset transfer to Tabula Sapiens**: apply the wells-trained model to TS's ~9 shared
      sites and ask whether the immune aging signal extends to epithelial, stromal and endothelial
      compartments that wells lacks. This is where TS becomes the validation set

---

## 6. Risks and carried-over lessons

Carried over from the kronos-jepa project in this repo (see that project's notes), which spent
weeks on a near-chance retrieval result:

1. **A paired-vs-unpaired similarity gap is not evidence of per-cell correspondence.** An MSE-style
   objective can satisfy it by matching population statistics. Only hard-negative retrieval against
   *same-sample* cells distinguishes real correspondence from matching the marginal.
2. **Run the baselines before training.** In the prior project the trained model turned out to be
   *worse* than concatenating untrained features. Knowing the baseline number early would have
   caught that months sooner.
3. **Watch for leakage between the training pool and the eval pool.** The prior project reported a
   10× inflated retrieval number because the exported embedding set included training cells.
4. **Batch effects masquerade as biology.** Donor ≡ sample ≡ batch here. A model that "knows the
   body" may only know the library prep. Control: check whether donor identity is still predictable
   after regressing out sample-level technical covariates.
5. **Signal ceiling is a real possible outcome.** It may be that other cells in an organ genuinely
   do not determine much about a given cell beyond its type prior. The baselines in Phase 2 will
   quantify that ceiling honestly, which is a publishable result either way.

---

## 7. Open questions to settle

- **Encoder input**: HVG vector (simple, fast) vs gene-token transformer (expressive, slow)?
  Leaning HVG-MLP for v0.
- **Latent dim** and whether to use a projector head separate from the representation used downstream.
- **Context size**: how many organ cells and body cells per target? (Compute cost is linear in this.)
- **Should the target be a single cell or a small block of cells?** V-JEPA predicts blocks; a block
  of cells from the same neighbourhood might be a more stable target than one noisy cell.
- **Does "body" context help at all beyond "organ" context?** This is the ablation that decides
  whether the project's central premise holds.

---

## 8. Log

- **2026-09-16** — Project started. Located and profiled the Tabula Sapiens v2 CellBender h5ad
  (3,151,505 × 36,601; 311 samples; 19 donors; 34 raw tissue labels; no `obsm`, no cell-type
  annotation). Confirmed compute: 3× H100 NVL, ~2.1 TB RAM available, 4.1 TB free on `/data`.
  Confirmed the `jepa` micromamba env works (torch 2.13.0+cu130, CUDA OK). Wrote this plan.
- **2026-09-16** — Profiled multi-organ coverage per donor: 5 donors have 15–20 organs (2.35 M cells),
  2 more have 5, the remaining 12 have 1–3. Recorded the consequences for what is claimable in §2.
- **2026-09-16** — Found `dt/tabula_sapiens_v2_cellxgene.h5ad` (45 GB): 1,136,218 cells, 24 donors,
  180 cell types, age 22–74, sex, ethnicity, `disease == normal` throughout, and precomputed
  `X_scvi`/`X_pca`/UMAPs. Verified the index join to the cellbender file: 1,037,960 cells match
  exactly (95.0% of cellxgene 10X cells, 32.9% of cellbender). Annotation is no longer a blocker.
  Revised §2 for what age can and cannot support: the 7 multi-organ donors span 45–69, so there is
  no young multi-organ body to contrast against.
- **2026-09-17** — **Correction to the 2026-09-16 entry.** The two files are not complementary
  datasets. Measured: identical cell indices for 1,037,960 cells; count vectors correlate 0.80–0.99;
  cellxgene used decontX and the other file used CellBender on the same libraries. The 2.11 M
  cellbender barcodes that do not join are rejected by QC, not extra biology — median 472 counts /
  127 genes versus 5,872 / 1,894 for joined cells, and 59.3% have under 200 genes. The earlier
  suggestion to train self-supervised on all 3.15 M cells was wrong and is withdrawn: it would have
  taught the model the structure of ambient RNA. **Working dataset is ~1.14 M cells / 24 donors**,
  cellxgene as the single source of truth, cellbender kept only as a denoising robustness arm.
- **2026-09-17** — Profiled the hierarchy's substrate. 15 cell types appear in ≥10 organs covering
  661,829 cells (58%); macrophage and CD8 T cells span 26 of 28 organs. Immune compartment is present
  in all 28 organs. All 7 multi-organ donors have blood, so the blood-as-proxy question is askable on
  the full cohort — now the recommended priority target. FACS-sorted samples are only 0.4% of 10X
  cells (sorting is confined to Smart-seq plates), so composition analyses are viable on 10X.
- **2026-09-17** — Profiled `dt/wells_2025.h5ad` (Immune aging project, Nat Immunol 2025): 1,281,499
  cells, 24 donors in two independent cohorts (Columbia 12 / Sanger 12), ages 20–75 evenly spread,
  14 immune-focused tissues, plus CMV / smoking / BMI covariates. 23 donors have ≥5 tissues and 18
  have blood plus ≥3 other tissues. 35,451 of its 35,475 genes are shared with Tabula Sapiens.
  **Flipped the planned roles**: for the aging arm wells_2025 is the primary dataset (TS has only 7
  multi-organ donors, all 45–69, so blood→age cannot be fitted there), and TS becomes the validation
  set for whether immune aging signal extends to non-immune compartments. Added Phase 6. Flagged CMV
  (17 pos / 7 neg, not confounded with age) as the confounder that could otherwise masquerade as age.
- **2026-09-17** — Surveyed external comparators (§4). Key facts: published PBMC scRNA-seq aging
  clocks reach MAE 8–10 y / r≈0.5 using 508 donors (we have 18), and pseudobulk clocks beat
  single-cell ones — so the Phase 6 pseudobulk baseline is strong. Zero-shot scGPT/Geneformer are
  documented to underperform plain HVG/scVI/Harmony baselines, matching the kronos-jepa lesson.
  MrVI and scPoli are the nearest published methods for donor-level variation and must be compared
  against; **MrVI is already installed** (`scvi.external.MRVI` in scvi-tools 1.4.2). Flagged that
  wells_2025 likely shares donors with the Domínguez Conde cross-tissue atlas (same ID scheme, same
  Columbia+Sanger structure), so Tabula Sapiens — a different consortium — is the genuinely
  independent validation set.
