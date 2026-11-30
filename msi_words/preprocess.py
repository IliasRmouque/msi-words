"""From spectra and raw embeddings to the arrays every analysis uses.

H&E embeddings
  raw        L2-normalised (what the model outputs)
  processed  + scan-stripe removal + Gaussian smoothing on the MSI grid (sigma 1 pixel)
MSI
  every spectrum divided by its total ion count, square-rooted, then (training sample)
  smoothed on the grid like the embeddings

features/pixels.parquet        one row per study pixel (slide, x, y, he_x, he_y, annotation3)
features/<model>.npz           cohort PCA (30) of the processed features, every study pixel
sample/                        the training sample: 3,000 pixels per slide (seed 0)
  msi.npy, <model>_raw.npy, <model>.npy, rows.npy (into pixels.parquet), slide.npy, mz.npy
sample/msi_full.npy            unsmoothed sqrt(TIC) spectra of every study pixel (float16)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from scipy import sparse

from . import annotations, cohort, config
from . import msi as msi_io
from .config import MODELS, PARAMS
from .encode import embedding_path


# --------------------------------------------------------------------------- grid filters

def l2_normalise(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def row_destripe(x, y, features, half_width=PARAMS.destripe_half_width, sigma_rows=PARAMS.destripe_sigma_rows):
    """Remove the scan-strip bands of the H&E scanner from tile embeddings.

    The scanner images the slide in strips about 1 mm wide; focus and colour drift from
    the edge to the middle of a strip, so embeddings carry horizontal bands (MSI rows run
    along H&E rows on this cohort). For each pixel, R = mean feature of its MSI row within
    +-half_width columns; the part of R that varies faster along y than a Gaussian of
    sigma_rows rows is subtracted.
    """
    x0, y0 = x - x.min(), y - y.min()
    shape = (y0.max() + 1, x0.max() + 1)
    present = np.zeros(shape, np.float32)
    present[y0, x0] = 1

    def row_box(a):
        return ndi.uniform_filter1d(a, 2 * half_width + 1, axis=1, mode="constant")

    def column_gauss(a):
        return ndi.gaussian_filter1d(a, sigma_rows, axis=0, mode="constant")

    count = row_box(present)
    weight = column_gauss(count * present)
    out = np.empty_like(features, dtype=np.float32)
    for j in range(features.shape[1]):
        grid = np.zeros(shape, np.float32)
        grid[y0, x0] = features[:, j]
        row_mean = row_box(grid) / np.maximum(count, 1e-6)
        slow = column_gauss(row_mean * count * present) / np.maximum(weight, 1e-6)
        out[:, j] = features[:, j] - (row_mean - slow)[y0, x0]
    return out


def gaussian_smooth(x, y, features, sigma=PARAMS.smooth_sigma):
    """Gaussian-weighted mean over the pixel's existing grid neighbours (radius 2 sigma).

    Weights are renormalised per pixel, so tissue edges and excluded pixels do not pull
    values towards zero. Linear, so it commutes with a PCA projection.
    """
    if not sigma:
        return np.asarray(features, dtype=np.float32)
    radius = int(np.ceil(2 * sigma))
    x, y = x - x.min() + radius, y - y.min() + radius
    index = -np.ones((y.max() + radius + 1, x.max() + radius + 1), np.int64)
    index[y, x] = np.arange(len(x))
    rows, cols, weights = [], [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            neighbour = index[y + dy, x + dx]
            exists = neighbour >= 0
            rows.append(np.flatnonzero(exists))
            cols.append(neighbour[exists])
            weights.append(np.full(exists.sum(), np.exp(-(dx * dx + dy * dy) / (2 * sigma ** 2)), np.float32))
    W = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(x), len(x)))
    W = sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    return np.asarray(W @ features, dtype=np.float32)


def tic_sqrt(spectra):
    spectra = np.array(spectra, dtype=np.float32)
    spectra /= np.maximum(spectra.sum(1, keepdims=True), 1e-12)
    return np.sqrt(spectra, out=spectra)


# --------------------------------------------------------------------------- per slide

def study_grid(slide_name):
    pixel_map = cohort.load_pixel_map(slide_name)
    rows = cohort.study_rows(pixel_map)
    return pixel_map, rows, pixel_map.x.values[rows], pixel_map.y.values[rows]


def raw_embedding(model, slide_name, rows):
    raw = np.load(embedding_path(model, slide_name), mmap_mode="r")
    out = l2_normalise(np.asarray(raw[rows]))
    assert np.isfinite(out).all(), f"{model} {slide_name}: non-finite embeddings"
    return out


def processed_embedding(model, slide_name):
    _, rows, x, y = study_grid(slide_name)
    features = row_destripe(x, y, raw_embedding(model, slide_name, rows))
    return gaussian_smooth(x, y, features)


def msi_spectra(slide_name, smooth=True):
    pixel_map, rows, x, y = study_grid(slide_name)
    spectra, _, mz = msi_io.load(slide_name)
    spectra = tic_sqrt(spectra[pixel_map.msi_row.values[rows]])
    return (gaussian_smooth(x, y, spectra) if smooth else spectra), mz


# --------------------------------------------------------------------------- samples

def sample_rows(counts, per_slide=PARAMS.pixels_per_slide, seed=PARAMS.seed):
    """One sorted draw per slide, from a single RNG, slide after slide."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, size=min(per_slide, n), replace=False)) for n in counts]


def global_sample(counts, per_slide=PARAMS.pixels_per_slide, seed=PARAMS.seed):
    """The sample as indices into the pooled pixel table."""
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    return np.concatenate([o + r for o, r in zip(offsets, sample_rows(counts, per_slide, seed))])


# --------------------------------------------------------------------------- pixel table

@dataclass
class Pixels:
    table: pd.DataFrame       # slide, x, y, he_x, he_y, annotation3; one row per study pixel
    slide_names: list
    slide_index: np.ndarray   # index into slide_names, per pixel

    def __len__(self):
        return len(self.table)

    def rows_of(self, slide_name):
        return np.flatnonzero(self.table.slide.values == slide_name)


def write_pixel_table():
    frames = []
    for slide in cohort.load_slides():
        pixel_map, rows, _, _ = study_grid(slide.name)
        frame = pixel_map.iloc[rows][["x", "y", "he_x", "he_y"]].reset_index(drop=True)
        frame.insert(0, "slide", slide.name)
        frame["annotation3"] = annotations.three_class(pixel_map.annotation_term.values[rows])
        frames.append(frame)
    config.work("features").mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(config.work("features", "pixels.parquet"), index=False)


def load_pixels() -> Pixels:
    table = pd.read_parquet(config.work("features", "pixels.parquet"))
    names = [s.name for s in cohort.load_slides()]
    index = pd.Categorical(table.slide, categories=names).codes.astype(np.int32)
    return Pixels(table, names, index)


# --------------------------------------------------------------------------- cohort PCA of each model

def cohort_features(models=MODELS, n_jobs=8):
    """PCA (30) of each model's processed features, fitted on the seed-0 sample, every
    pixel projected and divided by the root of the explained variance (total variance 1)."""
    from sklearn.decomposition import PCA
    slides = cohort.load_slides()
    counts = cohort.slide_pixel_counts(slides)
    sample = sample_rows(counts)
    for model in models:
        processed = Parallel(n_jobs=n_jobs)(delayed(processed_embedding)(model, s.name) for s in slides)
        pca = PCA(n_components=PARAMS.n_pcs, random_state=PARAMS.seed).fit(
            np.vstack([p[r] for p, r in zip(processed, sample)]))
        scale = float(np.sqrt(pca.explained_variance_.sum()))
        scores = np.vstack([((p - pca.mean_) @ pca.components_.T / scale).astype(np.float32) for p in processed])
        np.savez(config.work("features", f"{model}.npz"), scores=scores, explained=pca.explained_variance_ratio_)
        print(f"  {model}: {PARAMS.n_pcs} PCs keep {pca.explained_variance_ratio_.sum():.1%} of the variance",
              flush=True)


# --------------------------------------------------------------------------- training sample

def _slide_sample(slide, local_rows):
    spectra, mz = msi_spectra(slide.name)
    out = {"msi": spectra[local_rows], "mz": np.asarray(mz, int)}
    _, rows, _, _ = study_grid(slide.name)
    for model in MODELS:
        out[f"{model}_raw"] = raw_embedding(model, slide.name, rows[local_rows])
        out[model] = processed_embedding(model, slide.name)[local_rows]
    return out


def sample_dir(*parts):
    return config.work("sample", *parts)


def build_sample(n_jobs=6):
    sample_dir().mkdir(parents=True, exist_ok=True)
    slides = cohort.load_slides()
    counts = cohort.slide_pixel_counts(slides)
    local = sample_rows(counts)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    parts = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_slide_sample)(s, r) for s, r in zip(slides, local))
    assert all((p["mz"] == parts[0]["mz"]).all() for p in parts), "m/z axes differ between slides"
    np.save(sample_dir("mz.npy"), parts[0]["mz"])
    np.save(sample_dir("rows.npy"), np.concatenate([o + r for o, r in zip(offsets, local)]))
    np.save(sample_dir("slide.npy"), np.repeat([s.name for s in slides], [len(r) for r in local]))
    for block in ["msi"] + [f"{m}_raw" for m in MODELS] + list(MODELS):
        np.save(sample_dir(f"{block}.npy"), np.vstack([p[block] for p in parts]).astype(np.float32))


def build_full(n_jobs=6):
    """Unsmoothed sqrt(TIC) spectra of every study pixel, rows of pixels.parquet (float16)."""
    slides = cohort.load_slides()
    counts = cohort.slide_pixel_counts(slides)
    offsets = np.r_[0, np.cumsum(counts)]
    n_mz = len(np.load(config.work("msi", f"{slides[0].name}_mz.npy")))
    out = np.lib.format.open_memmap(sample_dir("msi_full.npy"), mode="w+", dtype=np.float16,
                                    shape=(offsets[-1], n_mz))
    for start in range(0, len(slides), n_jobs):
        batch = slides[start:start + n_jobs]
        done = Parallel(n_jobs=n_jobs)(delayed(lambda s: msi_spectra(s.name, smooth=False)[0].astype(np.float16))(s)
                                       for s in batch)
        for i, spectra in zip(range(start, start + len(batch)), done):
            out[offsets[i]:offsets[i + 1]] = spectra
        print(f"  full spectra {start + len(batch)}/{len(slides)} slides", flush=True)
    out.flush()


def load_sample():
    blocks = {b: np.load(sample_dir(f"{b}.npy")) for b in ["msi"] + [f"{m}_raw" for m in MODELS] + list(MODELS)}
    blocks["rows"] = np.load(sample_dir("rows.npy"))
    blocks["slide"] = np.load(sample_dir("slide.npy"))
    patient = {s.name: s.patient for s in cohort.load_slides()}
    blocks["patient"] = np.array([patient[s] for s in blocks["slide"]])
    return blocks


def run():
    write_pixel_table()
    cohort_features()
    build_sample()
    build_full()
