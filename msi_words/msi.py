"""imzML -> one spectrum of nominal masses per MSI pixel.

Steps (identical to the study's loader, reorganised to run in bounded memory):
  1. baseline: white top-hat of each spectrum along m/z, structuring element of 50 bins
  2. spatial smoothing: every m/z channel convolved with a normalised Gaussian
     (sigma 1 pixel, 19 x 19 window), pixels outside the acquisition counting as zero
  3. binning: maximum over the channels of each nominal mass, int(m/z)
     (599-3500 Da on the study instrument: 2,902 masses)

Steps 1 and 2 act on one spectrum or one channel at a time, and step 3 on whole nominal
masses, so the image is processed in blocks of channels cut at nominal-mass boundaries.
The top-hat output is staged in a float32 memmap next to the result and then deleted.
The study ran 1 and 2 with CuPy on the GPU; SciPy computes the same filters (CuPy is
used when available).

Output, per slide:
  msi/<slide>.npy           (n_pixels, n_masses) float32, imzML pixel order
  msi/<slide>_xy.parquet    x, y imzML coordinates (1-based) of each row
  msi/<slide>_mz.npy        the nominal masses (column names)
"""

import os
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import config
from .config import PARAMS


def _xp():
    try:
        import cupy
        import cupyx.scipy.ndimage as cndi
        cupy.zeros(1)
        return cupy, cndi
    except Exception:
        return np, ndi


def gaussian_kernel(radius=PARAMS.msi_kernel_radius, sigma=PARAMS.msi_kernel_sigma):
    x = np.linspace(-radius, radius, 2 * radius + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)    # separable: outer(k, k) is the 2-D kernel, sum 1


def paths(slide):
    d = config.work("msi")
    return d / f"{slide}.npy", d / f"{slide}_xy.parquet", d / f"{slide}_mz.npy"


def load(slide, rows=None, mmap=True):
    spectra_path, xy_path, mz_path = paths(slide)
    spectra = np.load(spectra_path, mmap_mode="r" if mmap else None)
    return (spectra if rows is None else spectra[rows]), pd.read_parquet(xy_path), np.load(mz_path)


def bin_imzml(imzml_path, slide, block_bins=4000):
    """block_bins: channels per block of step 2 (memory: ny * nx * block_bins * 4 bytes)."""
    from pyimzml.ImzMLParser import ImzMLParser

    out_path, xy_path, mz_path = paths(slide)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parser = ImzMLParser(str(imzml_path), include_spectra_metadata=None)
    mz, _ = parser.getspectrum(0)
    coords = np.array([c[:2] for c in parser.coordinates], dtype=np.int64)
    nx, ny = coords[:, 0].max(), coords[:, 1].max()
    n_channels = len(mz)
    xp, xndi = _xp()

    # 1. top-hat, spectrum by spectrum, into a (ny, nx, channels) staging memmap
    stage_path = out_path.with_suffix(".stage.npy")
    stage = np.lib.format.open_memmap(stage_path, mode="w+", dtype=np.float32, shape=(ny, nx, n_channels))
    batch = 256
    for start in range(0, len(coords), batch):
        idx = range(start, min(start + batch, len(coords)))
        spectra = [parser.getspectrum(i)[1] for i in idx]
        if any(len(s) != n_channels for s in spectra):
            raise ValueError(f"{imzml_path}: processed (non-continuous) imzML is not supported")
        block = xp.asarray(np.stack(spectra).astype(np.float32))
        block = xndi.white_tophat(block, size=(1, PARAMS.tophat_bins))
        block = block.get() if hasattr(block, "get") else block
        c = coords[start:start + len(idx)] - 1
        stage[c[:, 1], c[:, 0]] = block
    stage.flush()

    # 2-3. spatial Gaussian and nominal-mass maximum, block by block of whole masses
    nominal = mz.astype(int)
    masses, first = np.unique(nominal, return_index=True)
    bounds = np.r_[first, n_channels]
    kernel = xp.asarray(gaussian_kernel())
    result = np.empty((len(coords), len(masses)), np.float32)
    m = 0
    while m < len(masses):
        m_end = m + 1
        while m_end < len(masses) and bounds[m_end + 1] - bounds[m] <= block_bins:
            m_end += 1
        lo, hi = bounds[m], bounds[m_end]
        chunk = xp.asarray(np.ascontiguousarray(stage[:, :, lo:hi]))
        chunk = xndi.convolve1d(chunk, kernel, axis=0, mode="constant", cval=0.0)
        chunk = xndi.convolve1d(chunk, kernel, axis=1, mode="constant", cval=0.0)
        chunk = chunk[coords[:, 1] - 1, coords[:, 0] - 1]                   # (n_pixels, hi - lo)
        pooled = _max_per_mass(xp, chunk, bounds[m:m_end + 1] - lo)
        result[:, m:m_end] = pooled.get() if hasattr(pooled, "get") else pooled
        m = m_end
    del stage
    os.remove(stage_path)

    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, result)
    os.replace(tmp, out_path)
    pd.DataFrame({"x": coords[:, 0].astype(np.int32), "y": coords[:, 1].astype(np.int32)}).to_parquet(xy_path)
    np.save(mz_path, masses)
    print(f"  {slide}: {len(coords)} pixels, {n_channels} channels -> {len(masses)} masses "
          f"({time.time() - t0:.0f}s)", flush=True)


def _max_per_mass(xp, chunk, edges):
    return xp.stack([chunk[:, a:b].max(1) for a, b in zip(edges[:-1], edges[1:])], axis=1)


def run(slides=None, overwrite=False):
    from . import manifest
    for row in manifest.load().itertuples():
        if slides and row.slide not in slides:
            continue
        if paths(row.slide)[0].exists() and not overwrite:
            continue
        bin_imzml(row.imzml, row.slide)
