"""The study cohort: slides passing registration QC, their pixel maps, patients, campaigns."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, manifest


@dataclass(frozen=True)
class Slide:
    name: str
    he_file: str
    mpp: float
    patient: str
    campaign: str


def load_slides() -> list:
    """Slides passing registration QC, in manifest order.

    The order matters: training pixels are drawn slide after slide from one RNG.
    """
    qc = pd.read_csv(config.work("registration_qc.csv"))
    qc = qc[qc.qc_pass.astype(str) == "True"]
    meta = manifest.load().set_index("slide")
    return [Slide(r.slide, r.he_file, float(r.mpp), meta.patient[r.slide], meta.campaign[r.slide])
            for r in qc.itertuples()]


def load_pixel_map(slide_name) -> pd.DataFrame:
    return pd.read_parquet(config.work("registration", f"{slide_name}.parquet"))


def study_rows(pixel_map) -> np.ndarray:
    """Rows of the pixel map used in the study: inside the H&E and on tissue."""
    return np.flatnonzero(pixel_map.in_bounds.values & pixel_map.on_tissue.values)


def slide_pixel_counts(slides):
    return [len(study_rows(load_pixel_map(s.name))) for s in slides]


def patient_of(slide_name):
    return {s.name: s.patient for s in load_slides()}[slide_name]
