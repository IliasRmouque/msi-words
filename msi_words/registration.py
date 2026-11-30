"""MSI pixel -> H&E level-0 coordinates, through the optical scan of the MSI instrument.

  1. MSI grid -> scan.  The .mis file holds the acquisition polygon drawn by the operator
     on the scan, in scan pixels (or, without FlexImaging, a GeoJSON / Aperio / ASAP XML
     polygon drawn on the scan; see `acquisition_polygon`). The MSI pixels cover the same region with the same
     shape, so the axis-aligned scaling + shift that maps the extremes of the MSI pixel
     set (x - 1, y - 1) onto the extremes of the polygon places the MSI on the scan.
  2. Holes.  MSI pixels that fall on bright glass in the scan (Otsu threshold of the scan
     resampled on the MSI grid, 3 x 3 opening and closing) are dropped.
  3. scan -> H&E.  Rigid VALIS registration of the scan (reference) and the H&E: same
     section, so rigid. Points go through `warp_xy_from_to(..., non_rigid=False)`.
  4. Annotations.  Each mapped pixel takes the names of the H&E regions containing it.
  5. QC.  A slide is kept if the mapped grid step is 100 +- 10 um and at least 92% of its
     pixels land on tissue (holes were removed, so every pixel should be on tissue).

registration/<slide>.parquet: msi_row (row in msi/<slide>.npy), x, y, he_x, he_y,
annotation_term, in_bounds, on_tissue -- one row per MSI pixel that is not a hole.
registration_qc.csv: one row per slide.
"""

import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import annotations, config, manifest, slides
from . import msi as msi_io
from .config import PARAMS


# --------------------------------------------------------------------------- 1. MSI -> scan

def acquisition_polygon(path):
    """Vertices of the acquisition area(s), scan pixels: a FlexImaging .mis, or any polygon
    file `annotations.read_regions` reads (GeoJSON, Aperio or ASAP XML), all regions together.
    Only the extremes of the vertices are used (step 1)."""
    if not annotations._is_json(path):
        root = ET.parse(path).getroot()
        if root.find("Area") is not None:
            return mis_polygon(path)
    regions = annotations.read_regions(path)
    points = [p for _, polygon in regions for p in polygon.exterior.coords]
    if not points:
        raise ValueError(f"{path}: no polygon found")
    return np.array(points, dtype=float)


def mis_polygon(path):
    """Vertices of the acquisition area(s) in a FlexImaging .mis file, scan pixels."""
    points = []
    for area in ET.parse(path).getroot().findall("Area"):
        for point in area.findall("Point"):
            x, y = map(int, point.text.strip().split(","))
            points.append((x, y))
    if not points:
        raise ValueError(f"{path}: no <Area><Point> found")
    return np.array(points, dtype=float)


def msi_to_scan_matrix(x, y, polygon):
    """3 x 3 affine (scale + shift) taking MSI (x - 1, y - 1, 1) to scan pixels."""
    gx, gy = np.asarray(x) - 1, np.asarray(y) - 1
    sx = (polygon[:, 0].max() - polygon[:, 0].min()) / (gx.max() - gx.min())
    sy = (polygon[:, 1].max() - polygon[:, 1].min()) / (gy.max() - gy.min())
    tx = polygon[:, 0].min() - sx * gx.min()
    ty = polygon[:, 1].min() - sy * gy.min()
    return np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1]])


def apply(matrix, x, y):
    return (np.c_[np.asarray(x, float), np.asarray(y, float), np.ones(len(x))] @ matrix.T)[:, :2]


# --------------------------------------------------------------------------- 2. holes

def hole_mask(scan_path, x, y, matrix):
    """True for MSI pixels on bright glass in the scan."""
    import cv2
    scan = slides.read_scan(scan_path, grey=True)
    inverse = np.linalg.inv(matrix)
    resampled = cv2.warpAffine(scan, inverse[:2], (int(np.max(x)), int(np.max(y))))
    glass = cv2.threshold(resampled, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    kernel = np.ones((3, 3), np.uint8)
    glass = cv2.morphologyEx(glass, cv2.MORPH_OPEN, kernel)
    glass = cv2.morphologyEx(glass, cv2.MORPH_CLOSE, kernel)
    return glass[np.asarray(y) - 1, np.asarray(x) - 1] == 255


# --------------------------------------------------------------------------- 3. VALIS

def register_scan_to_he(scan_path, he_path, out_dir):
    """Rigid VALIS registration with the scan as reference; returns (scan slide, H&E slide)."""
    from valis import registration
    registrar = registration.Valis(str(out_dir), str(out_dir), name="valis", img_list=[str(he_path), str(scan_path)],
                                   reference_img_f=str(scan_path), align_to_reference=True,
                                   do_rigid=True, non_rigid_registrar_cls=None, create_masks=False)
    _, _, errors = registrar.register()
    if errors is not None and "D" in getattr(errors, "columns", []):
        print(f"    VALIS mean distance {errors['D'].mean():.1f}", flush=True)
    return registrar.get_slide(str(scan_path)), registrar.get_slide(str(he_path))


# --------------------------------------------------------------------------- 5. QC

def tissue_mask(slide):
    """Tissue on the lowest pyramid level: coloured or dark enough, holes filled."""
    from scipy import ndimage as ndi
    level = slide.level_count - 1
    rgb = np.asarray(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB"),
                     dtype=np.float32) / 255
    high, low = rgb.max(-1), rgb.min(-1)
    mask = ((high - low) / np.maximum(high, 1e-6) > 0.07) | (rgb.mean(-1) < 0.75)
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=3))
    mask = ndi.binary_dilation(mask, iterations=2)
    return mask, slide.level_downsamples[level], rgb


def grid_spacing(x, y, he_xy, mpp):
    """um per MSI grid step (x, y) of the least-squares affine MSI grid -> H&E, and residual."""
    G = np.c_[x, y, np.ones(len(x))]
    A, *_ = np.linalg.lstsq(G, he_xy, rcond=None)
    step = np.linalg.norm(A[:2], axis=1) * mpp
    resid = float(np.median(np.linalg.norm(G @ A - he_xy, axis=1)) * mpp)
    return step, resid


# --------------------------------------------------------------------------- one slide

def map_slide(row, scan_he=None, transform=None):
    """Pixel map and QC row of one slide. scan_he: (scan slide, H&E slide) to reuse a
    registration (VALIS slide objects); transform: a pinned 2 x 3 affine from the MSI grid
    (x, y) to H&E level-0 pixels, used instead of VALIS; registered with VALIS otherwise."""
    out_dir = config.work("registration", row.slide)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, xy, _ = msi_io.load(row.slide)
    x_all, y_all = xy.x.values, xy.y.values

    matrix = msi_to_scan_matrix(x_all, y_all, acquisition_polygon(row.mis))
    np.savetxt(out_dir / "msi_to_scan.txt", matrix)
    keep = ~hole_mask(row.scan, x_all, y_all, matrix)
    msi_row = np.flatnonzero(keep)
    x, y = x_all[keep], y_all[keep]

    if transform is not None:
        he_xy = np.c_[x, y, np.ones(len(x))] @ np.asarray(transform, float).T
    else:
        scan_slide, he_slide = scan_he or register_scan_to_he(row.scan, row.he, out_dir / "valis")
        scan_xy = apply(matrix, x - 1, y - 1)
        he_xy = np.asarray(scan_slide.warp_xy_from_to(scan_xy, he_slide, non_rigid=False), dtype=float)

    slide = slides.open_slide(row.he)
    mpp = slide.mpp
    width, height = slide.dimensions
    mask, downsample, thumb = tissue_mask(slide)
    in_bounds = (he_xy[:, 0] >= 0) & (he_xy[:, 0] < width) & (he_xy[:, 1] >= 0) & (he_xy[:, 1] < height)
    u = np.clip((he_xy[:, 0] / downsample).astype(int), 0, mask.shape[1] - 1)
    v = np.clip((he_xy[:, 1] / downsample).astype(int), 0, mask.shape[0] - 1)
    on_tissue = np.zeros(len(x), bool)
    on_tissue[in_bounds] = mask[v[in_bounds], u[in_bounds]]

    terms = (annotations.label_points(he_xy, annotations.read_regions(row.annotation))
             if row.annotation else np.full(len(x), "fnt", dtype=object))
    table = pd.DataFrame({"msi_row": msi_row.astype(np.int64), "x": x.astype(np.int32), "y": y.astype(np.int32),
                          "he_x": he_xy[:, 0].astype(np.float32), "he_y": he_xy[:, 1].astype(np.float32),
                          "annotation_term": terms, "in_bounds": in_bounds, "on_tissue": on_tissue})
    table.to_parquet(config.work("registration", f"{row.slide}.parquet"), index=False)

    step, resid = grid_spacing(x, y, he_xy, mpp)
    _overlay(row.slide, thumb, he_xy / downsample, annotations.three_class(terms), step.mean(), on_tissue.mean(),
             out_dir / "overlay.png")
    return {"slide": row.slide, "he_file": row.he, "mpp": mpp, "n_pixels": len(x),
            "n_holes": int((~keep).sum()), "spacing_um": float(step.mean()), "spacing_x_um": float(step[0]),
            "spacing_y_um": float(step[1]), "affine_resid_um": resid,
            "frac_in_bounds": float(in_bounds.mean()), "frac_on_tissue": float(on_tissue.mean())}


def _overlay(slide, thumb, points, classes, spacing, on_tissue, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {-1: "#e8a33d", 0: "#9a9892", 1: "#4a3aa7", 2: "#1baf7a"}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(thumb)
    step = slice(None, None, max(1, len(points) // 15000))
    for c, colour in colours.items():
        m = classes[step] == c
        ax.scatter(points[step][m, 0], points[step][m, 1], s=0.6, lw=0, c=colour, alpha=0.5,
                   label="other" if c < 0 else annotations.CLASS_NAMES[c])
    ax.set_title(f"{slide}  spacing {spacing:.0f} um  on tissue {on_tissue:.0%}", fontsize=9)
    ax.legend(markerscale=10, fontsize=7, loc="lower right")
    ax.axis("off")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def qc_pass(qc):
    return ((qc.spacing_um - PARAMS.qc_spacing_um).abs() < PARAMS.qc_spacing_tol_um) \
        & (qc.frac_on_tissue >= PARAMS.qc_min_on_tissue)


TRANSFORM_COLUMNS = ("a11", "a12", "a13", "a21", "a22", "a23")


def load_transforms(path):
    """slide -> 2 x 3 affine (MSI grid x, y, 1 -> H&E level-0 x, y)."""
    table = pd.read_csv(path)
    return {r.slide: np.array([getattr(r, c) for c in TRANSFORM_COLUMNS]).reshape(2, 3) for r in table.itertuples()}


def export_transforms(out):
    """The MSI grid -> H&E affine of every registered slide (the chain is affine: residual
    ~1e-10 um), so a registration can be pinned and shared without the VALIS files."""
    rows = []
    for slide in manifest.load().slide:
        path = config.work("registration", f"{slide}.parquet")
        if not path.exists():
            continue
        pm = pd.read_parquet(path)
        G = np.c_[pm.x.values, pm.y.values, np.ones(len(pm))].astype(float)
        A, *_ = np.linalg.lstsq(G, pm[["he_x", "he_y"]].to_numpy(float), rcond=None)
        rows.append({"slide": slide, **dict(zip(TRANSFORM_COLUMNS, A.T.ravel()))})
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.10g")
    print(f"{len(rows)} transforms -> {out}")


def run(slides=None, transforms=None):
    """transforms: CSV of pinned MSI -> H&E affines (export_transforms); VALIS otherwise."""
    pinned = load_transforms(transforms) if transforms else {}
    qc_path = config.work("registration_qc.csv")
    previous = pd.read_csv(qc_path) if qc_path.exists() else pd.DataFrame(columns=["slide"])
    rows = {r["slide"]: r for r in previous.to_dict("records")}
    for row in manifest.load().itertuples():
        if slides and row.slide not in slides:
            continue
        done = config.work("registration", f"{row.slide}.parquet").exists() and row.slide in rows \
            and not isinstance(rows[row.slide].get("error"), str)
        if done and not slides:                      # re-run a slide by naming it
            continue
        t0 = time.time()
        try:
            if transforms and row.slide not in pinned:
                raise KeyError(f"no pinned transform for {row.slide} in {transforms}")
            rows[row.slide] = map_slide(row, transform=pinned.get(row.slide))
            r = rows[row.slide]
            print(f"  {row.slide}: {r['spacing_um']:.0f} um, on tissue {r['frac_on_tissue']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:                       # keep going, report it
            print(f"  {row.slide}: FAILED {type(e).__name__}: {e}", flush=True)
            rows[row.slide] = {"slide": row.slide, "error": f"{type(e).__name__}: {e}"}
    qc = pd.DataFrame(list(rows.values()))
    if "spacing_um" in qc:
        qc["qc_pass"] = qc_pass(qc).fillna(False)
    order = list(manifest.load().slide)
    qc = qc.set_index("slide").loc[[s for s in order if s in rows]].reset_index()
    qc.to_csv(qc_path, index=False)
    try:
        from valis import registration
        registration.kill_jvm()
    except Exception:
        pass
    print(f"{int(qc.qc_pass.sum())}/{len(qc)} slides pass registration QC", flush=True)
    return qc
