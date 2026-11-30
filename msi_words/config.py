"""Paths and frozen study parameters.

Every stage reads and writes under one work directory (``--work``, default ``./work``):

    work/
      manifest.csv                  the cohort (copied from --manifest at the first stage)
      msi/<slide>.npy, <slide>_xy.parquet   binned spectra of every imzML pixel
      registration/<slide>/         VALIS files, msi_to_scan.txt, overlay.png
      registration/<slide>.parquet  pixel map: MSI pixel -> H&E level-0, annotation, QC flags
      registration_qc.csv           slides passing the registration QC are the study cohort
      embeddings/<model>/<slide>.npy   one embedding per in-bounds MSI pixel
      features/                     pixel table, processed features, cohort PCA per model
      sample/                       the 3,000-pixel-per-slide training sample, full MSI
      results/                      one folder per analysis, paper tables in results/paper/
"""

import os
from dataclasses import dataclass
from pathlib import Path

# the environment variable carries the work directory into joblib worker processes
WORK = Path(os.environ.get("MSI_WORDS_WORK", "work")).resolve()


def set_work(path):
    global WORK
    WORK = Path(path).resolve()
    os.environ["MSI_WORDS_WORK"] = str(WORK)


def work(*parts) -> Path:
    return WORK.joinpath(*parts)


def manifest_path() -> Path:
    return work("manifest.csv")


def results(*parts) -> Path:
    return work("results", *parts)


MODELS = ("conch", "virchow2", "uni2_h")          # Part A: the three foundation models
JOINT = "joint"
CLUSTERINGS = MODELS + (JOINT, "consensus")       # the five clusterings of Part A
MODEL_LABELS = {"conch": "CONCH", "virchow2": "Virchow2", "uni2_h": "UNI2-h", "plip": "PLIP",
                "joint": "Joint", "consensus": "Consensus"}


@dataclass(frozen=True)
class Params:
    # MSI
    tophat_bins: int = 50            # baseline: white top-hat along m/z, in spectrum bins
    msi_kernel_radius: int = 9       # spatial Gaussian at loading: 19 x 19 kernel...
    msi_kernel_sigma: float = 1.0    # ...sigma 1 MSI pixel
    # registration QC
    qc_spacing_um: float = 100.0
    qc_spacing_tol_um: float = 10.0
    qc_min_on_tissue: float = 0.92
    # tiles: every model sees its native input at 0.5 um/px (20x)
    tile_mpp: float = 0.5
    # H&E feature processing
    destripe_half_width: int = 25    # MSI columns averaged on each side
    destripe_sigma_rows: float = 6.0
    smooth_sigma: float = 1.0        # MSI pixels, for both MSI and H&E features
    n_pcs: int = 30
    pixels_per_slide: int = 3000     # training sample
    n_replicates: int = 5            # agreement: refits with a new sample and seed
    kmeans_n_init: int = 4
    ks: tuple = (3, 6, 10, 20, 40)
    consensus_cuts: tuple = (6, 10, 20, 40)
    # prediction
    msi_pcs: int = 100
    n_folds: int = 5
    n_repeats: int = 3               # Part A: 3 x 5 patient folds; Part B uses repeat 0
    n_inner: int = 3
    min_class_px: int = 200          # within-slide AUC: pixels of each class needed
    n_bootstrap: int = 2000
    seed: int = 0


PARAMS = Params()
