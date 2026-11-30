"""The paper's illustrations: registration chain and cluster maps on one slide.

registration   (a) MSI PCA on its grid, (b) step 1: MSI grid scaled onto the .mis polygon
               on the scan, (c) step 2: scan / H&E checkerboard, (d) H&E annotations,
               (e) MSI in the H&E frame, (f) one MSI pixel and its 224 um CONCH tile.
               MSI -> H&E is affine (rigid chain), recovered exactly from the pixel map.
cluster_maps   the three models' direct k-means (cohort fit, replicate 0) on one slide,
               ids matched to CONCH's.

results/figures/registration_<slide>.{pdf,png}, cluster_maps_<slide>_k<k>.png
"""

import numpy as np
import pandas as pd

from . import annotations, cohort, config, manifest
from . import msi as msi_io
from .config import MODEL_LABELS, MODELS, PARAMS
from .learn import kmeans, predict_in_batches
from .preprocess import global_sample, tic_sqrt
from .registration import mis_polygon

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948",
           "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
CLASS_COLOURS = {0: "#3a9e4f", 2: "#d1453b", 1: "#2f6fd0"}
CLASS_LABELS = {0: "non-tumoural", 2: "HCC", 1: "CCA"}


def _out(name):
    path = config.results("figures")
    path.mkdir(parents=True, exist_ok=True)
    return path / name


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif"})
    return plt


def _clean_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def fit_affine(src, dst):
    A = np.c_[src, np.ones(len(src))]
    M, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return np.r_[M.T, [[0, 0, 1]]], np.abs(A @ M - dst).max()


def apply(M, pts):
    return pts @ M[:2, :2].T + M[:2, 2]


def he_thumbnail(he_file, downsample=16):
    import openslide
    wsi = openslide.OpenSlide(he_file)
    level = wsi.get_best_level_for_downsample(downsample)
    ds = wsi.level_downsamples[level]
    return wsi, ds, np.asarray(wsi.read_region((0, 0), level, wsi.level_dimensions[level]).convert("RGB"))


def crop_around(points, image, pad_frac):
    pad = pad_frac * np.ptp(points, 0).max()
    x0, y0 = np.maximum(points.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(points.max(0) + pad, image.shape[1::-1]).astype(int)
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- registration

def msi_rgb(slide, pixel_map):
    """First 3 PCs of the sqrt(TIC) spectra as RGB on the MSI grid (transparent elsewhere)."""
    spectra, _, _ = msi_io.load(slide)
    X = tic_sqrt(spectra[pixel_map.msi_row.values])
    X -= X.mean(0)
    sub = np.random.default_rng(0).choice(len(X), min(8000, len(X)), replace=False)
    _, _, vt = np.linalg.svd(X[sub], full_matrices=False)
    pcs = X @ vt[:3].T
    lo, hi = np.percentile(pcs, [1, 99], axis=0)
    pcs = np.clip((pcs - lo) / (hi - lo), 0, 1)
    img = np.ones((int(pixel_map.y.max()) + 1, int(pixel_map.x.max()) + 1, 4), np.float32)
    img[..., 3] = 0
    xs, ys = pixel_map.x.values.astype(int), pixel_map.y.values.astype(int)
    img[ys, xs, :3] = pcs
    img[ys, xs, 3] = 1
    return img


def registration_figure(slide):
    import cv2
    import tifffile
    from matplotlib.patches import Rectangle
    plt = _plt()
    row = manifest.slide_row(slide)
    pm = cohort.load_pixel_map(slide)
    wsi, ds, he = he_thumbnail(row.he)
    mpp = float(wsi.properties["openslide.mpp-x"])

    shift = np.array([[1, 0, -1], [0, 1, -1], [0, 0, 1]], float)          # step 1 acts on (x - 1, y - 1)
    M_msi_scan = np.loadtxt(config.work("registration", slide, "msi_to_scan.txt")) @ shift
    M_msi_he, resid = fit_affine(pm[["x", "y"]].to_numpy(float), pm[["he_x", "he_y"]].to_numpy(float))
    print(f"  MSI -> H&E affine fit, max residual {resid * mpp:.2g} um")
    M_scan_he = M_msi_he @ np.linalg.inv(M_msi_scan)

    scan = tifffile.imread(row.scan)
    poly = mis_polygon(row.mis)
    regions = annotations.read_aperio_xml(row.annotation) if row.annotation else []
    rgb = msi_rgb(slide, pm)

    to_thumb = np.diag([1 / ds, 1 / ds, 1])
    x0, y0, x1, y1 = crop_around(apply(to_thumb @ M_msi_he, pm[["x", "y"]].to_numpy(float)), he, 0.06)
    to_crop = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ to_thumb
    he_c = he[y0:y1, x0:x1]
    hw = (he_c.shape[1], he_c.shape[0])
    if scan.ndim == 2:
        scan = np.repeat(scan[..., None], 3, axis=2)
    scan_w = cv2.warpAffine(scan[..., :3], (to_crop @ M_scan_he)[:2], hw, flags=cv2.INTER_LINEAR,
                            borderValue=(255, 255, 255))
    tile = max(hw) // 8
    yy, xx = np.mgrid[:hw[1], :hw[0]]
    checker = np.where((((yy // tile) + (xx // tile)) % 2).astype(bool)[..., None], scan_w, he_c)
    msi_w = cv2.warpAffine(rgb, (to_crop @ M_msi_he)[:2], hw, flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1, 0))

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    _clean_axes(axes)

    def title(ax, letter, text):
        ax.set_title(f"({letter}) {text}", fontsize=8, loc="left", pad=3)

    ax = axes[0, 0]
    ax.imshow(rgb, interpolation="nearest")
    ax.add_patch(Rectangle((rgb.shape[1] * 0.06, rgb.shape[0] * 0.93), 10, 1.2, color="k"))
    ax.text(rgb.shape[1] * 0.06 + 5, rgb.shape[0] * 0.91, "1 mm", ha="center", va="bottom", fontsize=6)
    title(ax, "a", "MSI (PCA of spectra), 100 µm grid")

    ax = axes[0, 1]
    grid_scan = apply(M_msi_scan, pm[["x", "y"]].to_numpy(float))
    bx0, by0 = np.maximum(np.minimum(poly.min(0), grid_scan.min(0)) - 150, 0)
    bx1, by1 = np.maximum(poly.max(0), grid_scan.max(0)) + 150
    ax.imshow(scan[int(by0):int(by1), int(bx0):int(bx1)])
    occupied = set(zip(pm.x, pm.y))
    edge = np.array([any((x + dx, y + dy) not in occupied for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                     for x, y in zip(pm.x, pm.y)])
    ax.scatter(grid_scan[edge, 0] - bx0, grid_scan[edge, 1] - by0, s=0.6, c="#ffd21f", lw=0, label="MSI grid, scaled")
    p = np.vstack([poly, poly[:1]])
    ax.plot(p[:, 0] - bx0, p[:, 1] - by0, color="#d1453b", lw=1, label="acquisition polygon (.mis)")
    ax.legend(loc="lower left", fontsize=5.5, frameon=True, markerscale=12, handlelength=1.2)
    title(ax, "b", "Step 1: MSI → optical scan")

    axes[0, 2].imshow(checker)
    title(axes[0, 2], "c", "Step 2: scan → H&E (VALIS, rigid)")

    ax = axes[1, 0]
    ax.imshow(he_c)
    seen = set()
    for name, polygon in regions:
        c = int(annotations.three_class([name])[0])
        if c < 0:
            continue
        q = apply(to_crop, np.asarray(polygon.exterior.coords))
        ax.plot(q[:, 0], q[:, 1], color=CLASS_COLOURS[c], lw=1, label=None if c in seen else CLASS_LABELS[c])
        seen.add(c)
    if seen:
        ax.legend(loc="lower left", fontsize=5.5, frameon=True, handlelength=1.2)
    title(ax, "d", "H&E with pathologist annotations")

    ax = axes[1, 1]
    ax.imshow(he_c)
    ax.imshow(msi_w, alpha=0.6)
    title(ax, "e", "MSI → scan → H&E")

    # zoom: an HCC pixel next to CCA near the centre, or the most central pixel
    cls = {(x, y): c for x, y, c in zip(pm.x, pm.y, annotations.three_class(pm.annotation_term.values))}
    cand = [(x, y) for (x, y), c in cls.items() if c == 2
            and any(cls.get((x + dx, y + dy)) == 1 for dx in (-3, 0, 3) for dy in (-3, 0, 3))]
    cand = np.array(cand if cand else pm[["x", "y"]].to_numpy())
    centre_msi = cand[np.argmin(np.linalg.norm(cand - cand.mean(0), axis=1))]
    centre_he = apply(M_msi_he, centre_msi[None].astype(float))[0]
    half_px = 650 / mpp
    zds = wsi.level_downsamples[1]
    zx0, zy0 = (centre_he - half_px).astype(int)
    size = int(2 * half_px / zds)
    zoom = np.asarray(wsi.read_region((zx0, zy0), 1, (size, size)).convert("RGB"))
    zb = apply(to_crop, np.array([[zx0, zy0], [zx0 + 2 * half_px, zy0 + 2 * half_px]]))
    ax.add_patch(Rectangle(zb[0], *(zb[1] - zb[0]), fill=False, ec="k", lw=0.8))

    ax = axes[1, 2]
    ax.imshow(zoom)
    near = pm[(abs(pm.x - centre_msi[0]) <= 8) & (abs(pm.y - centre_msi[1]) <= 8)]
    pts = (near[["he_x", "he_y"]].to_numpy(float) - [zx0, zy0]) / zds
    ax.scatter(pts[:, 0], pts[:, 1], s=4, c="k", lw=0)
    c = (centre_he - [zx0, zy0]) / zds
    px, tl = 100 / mpp / zds, 224 / mpp / zds
    ax.add_patch(Rectangle(c - tl / 2, tl, tl, fill=False, ec="#e08a00", lw=1.2, label="H&E tile (224 µm)"))
    ax.add_patch(Rectangle(c - px / 2, px, px, fill=False, ec="#1f4e9e", lw=1.2, label="MSI pixel (100 µm)"))
    ax.set_xlim(0, size), ax.set_ylim(size, 0)
    ax.legend(loc="lower left", fontsize=5.5, frameon=True, handlelength=1.2)
    title(ax, "f", "Pairing an MSI pixel with its H&E tile")

    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    out = _out(f"registration_{slide}.pdf")
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"  -> {out}")


# --------------------------------------------------------------------------- cluster maps

def cluster_maps(slide, k=6):
    import cv2
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from scipy.optimize import linear_sum_assignment
    plt = _plt()
    pixels = pd.read_parquet(config.work("features", "pixels.parquet"))
    sample = global_sample(cohort.slide_pixel_counts(cohort.load_slides()))
    labels = {}
    for m in MODELS:
        scores = np.load(config.work("features", f"{m}.npz"))["scores"]
        labels[m] = predict_in_batches(kmeans(scores[sample], k, PARAMS.seed), scores)
    for name in MODELS[1:]:                                   # match ids to CONCH's
        table = np.zeros((k, k))
        np.add.at(table, (labels[name], labels["conch"]), 1)
        r, c = linear_sum_assignment(-table)
        rename = np.empty(k, int)
        rename[r] = c
        labels[name] = rename[labels[name]]

    rows = np.flatnonzero(pixels.slide.values == slide)
    px = pixels.iloc[rows]
    _, ds, he = he_thumbnail(manifest.slide_row(slide).he)
    M, _ = fit_affine(px[["x", "y"]].to_numpy(float), px[["he_x", "he_y"]].to_numpy(float) / ds)
    x0, y0, x1, y1 = crop_around(apply(M, px[["x", "y"]].to_numpy(float)), he, 0.04)
    he_c = he[y0:y1, x0:x1]
    warp = M[:2].copy()
    warp[:, 2] -= [x0, y0]
    W, H = int(px.x.max()) + 2, int(px.y.max()) + 2

    def to_he(values):
        grid = np.full((H, W), -1, np.float32)
        grid[px.y.values.astype(int), px.x.values.astype(int)] = values
        out = cv2.warpAffine(grid, warp, (he_c.shape[1], he_c.shape[0]), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        return np.ma.masked_less(out, 0)

    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.75), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.5]})
    _clean_axes(axes)
    cmap = ListedColormap(PALETTE[:k])
    axes[0].imshow(he_c)
    axes[0].set_title("H&E", fontsize=8)
    for ax, name in zip(axes[1:4], MODELS):
        ax.imshow(he_c)
        ax.imshow(to_he(labels[name][rows].astype(float)), cmap=cmap, vmin=0, vmax=k - 1,
                  interpolation="nearest", alpha=0.85)
        ax.set_title(MODEL_LABELS[name], fontsize=8)
    axes[4].legend(handles=[Patch(color=PALETTE[c], label=f"cluster {c + 1}") for c in range(k)],
                   loc="center", fontsize=6.5, frameon=False, title=f"k = {k}", title_fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    out = _out(f"cluster_maps_{slide}_k{k}.png")
    fig.savefig(out, dpi=250)
    plt.close(fig)
    print(f"  -> {out}")
