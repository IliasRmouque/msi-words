"""Embed the H&E tile centred on every in-bounds MSI pixel, at each model's native input.

Tiles are read at level 0 over the model's field of view at 0.5 um/px (448 px = 224 um
for CONCH, 224 px = 112 um for Virchow2, UNI2-h and PLIP) and resized by the model's own
preprocessing. Off-slide areas are white.

embeddings/<model>/<slide>.npy: (n_pixel_map_rows, dim) float16, NaN outside the H&E.
Written atomically, so an interrupted run resumes slide by slide.
"""

import os
import time

import numpy as np
from PIL import Image

from . import cohort, config
from .config import PARAMS
from .encoders import build_encoder


def embedding_path(model, slide_name):
    return config.work("embeddings", model, f"{slide_name}.npy")


def read_tile(slide, x, y, size):
    """Square of `size` level-0 pixels centred on (x, y); off-slide areas become white."""
    half = size // 2
    region = slide.read_region((int(round(x)) - half, int(round(y)) - half), 0, (size, size))
    if region.getextrema()[3][0] < 255:
        background = Image.new("RGBA", region.size, (255, 255, 255, 255))
        background.alpha_composite(region)
        region = background
    return region.convert("RGB")


def level0_tile_size(input_px, slide_mpp):
    return int(round(input_px * PARAMS.tile_mpp / slide_mpp))


class TileDataset:
    def __init__(self, he_file, centres, size, preprocess):
        self.he_file, self.centres, self.size, self.preprocess = he_file, centres, size, preprocess
        self.slide = None

    def __len__(self):
        return len(self.centres)

    def __getitem__(self, i):
        import openslide
        if self.slide is None:                 # one file handle per worker
            self.slide = openslide.OpenSlide(self.he_file)
        x, y = self.centres[i]
        return self.preprocess(read_tile(self.slide, x, y, self.size))


def encode_slide(slide, encoder, out_file, batch_size, workers):
    import torch
    from torch.utils.data import DataLoader

    pixel_map = cohort.load_pixel_map(slide.name)
    rows = np.flatnonzero(pixel_map.in_bounds.values)
    size = level0_tile_size(encoder.input_px, slide.mpp)
    tiles = TileDataset(slide.he_file, pixel_map[["he_x", "he_y"]].values[rows], size, encoder.preprocess)
    loader = DataLoader(tiles, batch_size=batch_size, num_workers=workers, pin_memory=True)
    start = time.time()
    batches = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch in loader:
            batches.append(encoder.encode(batch.cuda(non_blocking=True)).float().cpu().numpy())
    embeddings = np.full((len(pixel_map), encoder.dim), np.nan, np.float16)
    embeddings[rows] = np.concatenate(batches).astype(np.float16)
    tmp = f"{out_file}.tmp.npy"
    np.save(tmp, embeddings)
    os.replace(tmp, out_file)
    print(f"  {slide.name}: {len(rows)} tiles, {len(rows) / (time.time() - start):.0f} tiles/s", flush=True)


def run(model, slides=None, batch_size=256, workers=8):
    config.work("embeddings", model).mkdir(parents=True, exist_ok=True)
    encoder = build_encoder(model)
    for slide in cohort.load_slides():
        out_file = embedding_path(model, slide.name)
        if out_file.exists() or (slides and slide.name not in slides):
            continue
        encode_slide(slide, encoder, out_file, batch_size, workers)
