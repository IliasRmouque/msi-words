# Querying Mass Spectrometry Imaging with Words through Pathology Foundation Models

Code to reproduce the paper from the raw files: MALDI-MSI (`.imzML`/`.ibd`), the
FlexImaging method file holding the acquisition polygon (`.mis`), the optical scan
taken by the MSI instrument (`.tif`), and the H&E whole-slide image (`.svs`) of the same
section with its pathologist annotation (Aperio `.xml`).

```
imzML ──► nominal-mass spectra ──┐
.mis + scan ──► MSI→scan affine  ├─► pixel map: every MSI pixel on the H&E, labelled
scan + H&E ──► VALIS rigid      ─┘        │
                                          ├─► H&E tile per pixel ─► CONCH / Virchow2 / UNI2-h / PLIP
                                          │
            Part A: MSI → foundation-model embeddings and clusterings (held-out patients)
            Part B: MSI encoder bound to CONCH's image-text space → text queries on MSI
```

## Install

```bash
conda env create -f environment.yml
conda activate msi-words
huggingface-cli login      # CONCH, UNI2-h and Virchow2 are gated: request access on their pages first
python -m pytest tests     # unit tests, no data needed
```

Tested on Linux, Python 3.11, one RTX 4090 (24 GB), 125 GB RAM. The environment pins
the versions the paper's numbers were produced with; VALIS in particular breaks with
newer `pydantic`, `xmlschema` and `jgo`.

## Data: the manifest

One CSV row per slide (see [cohort/manifest.csv](cohort/manifest.csv), the study's cohort):

| column | content |
|---|---|
| `slide` | slide id |
| `patient` | patient id: all slides of a patient fall in the same fold |
| `campaign` | MSI acquisition campaign (only for leave-one-campaign-out) |
| `imzml` | `.imzML`, with its `.ibd` next to it (continuous mode) |
| `mis` | `.mis` with the `<Area><Point>` acquisition polygon in scan pixels |
| `scan` | optical scan `.tif` the polygon was drawn on |
| `he` | H&E `.svs`, stained after MSI on the same section |
| `annotation` | Aperio ImageScope `.xml` on that H&E (may be empty) |

Relative paths are resolved against `--data-root`. If your files follow the study's
layout `<root>/<slide>/MALDI/{*.imzML,*.mis,*.tif}` and `<root>/<slide>/WSI/{*.svs,*.xml}`,
`python -m msi_words build-manifest <root> manifest.csv` writes one; check it when a
folder holds several candidate files. Annotation region names are mapped to the three
classes as in the study: `fnt` (non-tumoural liver, NTL), `chc` (HCC), `cck`/`cca` (CCA).
Pixels outside every region are NTL; pixels in several regions, grey zones, unspecified
tumour or vascular invasion are left out of the evaluation.

## Run

```bash
# the study's cohort, with its registrations pinned (see "Registration" below)
./run_all.sh cohort/manifest.csv /path/to/data work cohort/transforms.csv
# any other cohort: registered with VALIS
./run_all.sh my_manifest.csv /path/to/data work
```

or stage by stage (`python -m msi_words --work work <stage>`, each stage caches its output
and skips finished work; `python -m msi_words -h` lists them):

| stage | does | paper | time (study, 58 slides) |
|---|---|---|---|
| `manifest --from CSV --data-root DIR` | checks the files, copies the manifest | | |
| `msi` | top-hat baseline (50 bins), Gaussian σ = 1 px, max per nominal mass (2,902 masses, 599–3,500 Da) | Data | ~2 min/slide (CPU; CuPy used if installed) |
| `register` | `.mis` polygon → MSI-to-scan scaling; glass holes removed; VALIS rigid scan→H&E; annotations; QC (grid step 100 ± 10 µm, ≥ 92 % on tissue) | Registration, Fig. 1 | ~1 min/slide |
| `encode conch\|virchow2\|uni2_h\|plip` | tile centred on every pixel at 0.5 µm/px: 448 px (224 µm) for CONCH, 224 px (112 µm) for the others | Pairing | ~2.5 h (CONCH), ~4 h each (Virchow2, UNI2-h) |
| `preprocess` | pixel table, processed embeddings (stripe removal, σ = 1 smoothing), cohort PCA, training sample (3,000 px/slide) | Pairing | ~20 min |
| `part-a` | `agreement` (CKA, cluster ARI), `features` (MSI → embeddings), `clusters` (MSI → five clusterings) | Part A, Tables 1–3 | a few hours (GPU) |
| `part-b --space conch` | ridge / cosine / InfoNCE encoders, supervised baseline, zero-shot evaluation, bootstrap CIs, in-fold centring check | Part B, Table 4 | ~30 min |
| `loco` | leave one campaign out | Part B, LOCO | ~30 min |
| `part-b --space plip` | the same with PLIP as the anchor | Part B, other VLM | ~30 min |
| `maps`, `figures` | prompt maps, registration and cluster-map figures | | minutes |
| `report` | every table and in-text number: `work/results/paper/report.md` | | |

Disk: ~0.5 GB of spectra and ~1 GB of embeddings per slide, plus a 15 GB staging file
while a slide is binned.

## What the numbers depend on

* **Patient folds.** Patient-grouped 5-fold CV (Part A: repeated 3 times; Part B: the first
  repetition), seeded; every fitted step (PCA, clusterings, predictors, hyperparameters)
  is refitted on the training patients of each fold.
* **Slide order.** The training sample is drawn slide after slide from one random
  generator, in the order of the manifest's slides that pass QC. Keep the order to
  reproduce the sample.
* **GPU training** is not bit-deterministic; expect differences in the second decimal
  of the MLP-based scores between runs. Ridge and PCA are deterministic.
* **k-means**: scikit-learn. The study ran the cohort agreement analysis with cuML on the
  GPU (used automatically if installed); the partitions differ, the agreement ranges
  barely do.
* **Registration.** VALIS is deterministic in this environment, but it does not reproduce
  the study's registrations: re-registering the 58 slides from scratch moved most slides by
  ~15 µm, and 5 slides by enough to change their QC outcome (52 instead of 51 pass). The
  chain MSI → scan → H&E is affine, so the study's registrations are shipped as one 2 × 3
  affine per slide in [cohort/transforms.csv](cohort/transforms.csv);
  `register --transforms cohort/transforms.csv` recomputes holes, labels and QC from the
  raw files but takes the MSI → H&E map from there. It reproduces the study's pixel maps
  (coordinates within 0.02 px, identical labels and QC). For a new cohort, run `register`
  without it and check `registration/<slide>/overlay.png`; `export-transforms` pins your own.

## Validation against the study's own outputs

The pipeline was checked against the intermediate files of the original study code:

| step | result |
|---|---|
| `msi` | same 2,902 masses and pixels; max relative difference 1.4 × 10⁻⁶ (float rounding of the GPU filters) |
| `register` (holes, mapping with the study's VALIS registrations, labels, QC flags) | identical |
| `register --transforms cohort/transforms.csv` | coordinates within 0.02 px, labels and QC identical |
| annotation labels | identical on all 57 annotated slides |
| `encode` (CONCH, Virchow2, UNI2-h, PLIP) | identical up to float16 rounding (cosine 1.0000) |

PAPER_NUMBERS_PLACEHOLDER

## Not included

The architecture comparison of Part A (“Larger Models”) (spectral and spatial transformers, 7 × 7 context MLP),
which does not change any conclusion, is not part of this repository.

## Citation

Ilias Rmouque, Hélène Cazier, Aurélie Beaufrère, Audrey Beaufils, Cédric Wemmert.
*Querying Mass Spectrometry Imaging with Words through Pathology Foundation Models.*

## Layout

```
msi_words/
  manifest.py      the cohort table
  msi.py           imzML -> nominal-mass spectra
  registration.py  .mis affine, holes, VALIS, annotations, QC
  annotations.py   Aperio XML, region names -> classes
  encoders.py      CONCH, Virchow2, UNI2-h, PLIP
  encode.py        tiles and embeddings
  preprocess.py    grid filters, pixel table, cohort PCA, training sample
  learn.py         folds, PCA, ridge, MLP, softmax, k-means (torch)
  part_a.py        agreement, MSI -> features, MSI -> clusters
  prompts.py       the 12 classes, CONCH templates, 173-term open vocabulary
  part_b.py        MSI -> CONCH/PLIP space, zero-shot evaluation, CIs, LOCO, maps
  figures.py       registration and cluster-map figures
  report.py        the paper's tables
cohort/manifest.csv   the study's 58 slides (51 pass QC)
cohort/transforms.csv the study's registrations, MSI grid -> H&E affine per slide
```
