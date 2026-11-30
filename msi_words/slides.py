"""Whole-slide images and optical scans, whatever their format.

`open_slide(path)` returns an object with the OpenSlide API the pipeline uses
(dimensions, level_count, level_dimensions, level_downsamples,
get_best_level_for_downsample, read_region) plus `mpp`, the level-0 um per pixel:

  * OME-TIFF (.ome.tif / .ome.tiff, or any TIFF whose description is OME-XML): read with
    pyvips. Pyramids stored as SubIFDs (bfconvert, QuPath, VALIS) or as successive pages
    (older writers) are both understood; RGB may be interleaved or stored as three
    single-channel planes. The pixel size is OME's PhysicalSizeX.
  * everything else: OpenSlide (Aperio .svs, Hamamatsu .ndpi, MIRAX .mrxs, Leica .scn,
    Ventana .bif, Philips TIFF, DICOM, generic tiled TIFF, ...). The pixel size is
    openslide.mpp-x, else the TIFF resolution tags.

`read_scan(path)` reads the (small) optical scan of the MSI instrument as an array.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

OME_SUFFIXES = (".ome.tif", ".ome.tiff", ".ome.tf2", ".ome.tf8", ".ome.btf")
# whole-slide image suffixes `build-manifest` looks for (OpenSlide's formats and OME-TIFF)
SLIDE_SUFFIXES = (".svs", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".vmu", ".svslide", ".dcm",
                  ".tif", ".tiff") + OME_SUFFIXES
_UM_PER_UNIT = {"m": 1e6, "cm": 1e4, "mm": 1e3, "µm": 1.0, "um": 1.0, "nm": 1e-3, "Å": 1e-4}


def is_ome_tiff(path) -> bool:
    name = str(path).lower()
    if name.endswith(OME_SUFFIXES):
        return True
    if not name.endswith((".tif", ".tiff", ".btf", ".tf2", ".tf8")):
        return False
    import tifffile
    try:
        with tifffile.TiffFile(path) as tif:
            return bool(tif.is_ome)
    except Exception:
        return False


def open_slide(path):
    return OmeTiffSlide(path) if is_ome_tiff(path) else OpenSlideSlide(path)


def stem(path) -> str:
    """File name without its extension, '.ome' included: 'a.ome.tif' -> 'a'."""
    name = Path(path).name
    for suffix in sorted(OME_SUFFIXES + SLIDE_SUFFIXES + (".geojson", ".json", ".xml"), key=len, reverse=True):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    return Path(path).stem


# --------------------------------------------------------------------------- OpenSlide

class OpenSlideSlide:
    def __init__(self, path):
        import openslide
        self._slide = openslide.OpenSlide(str(path))
        self.path = str(path)

    def __getattr__(self, name):               # dimensions, levels, read_region, properties, ...
        return getattr(self._slide, name)

    @property
    def mpp(self) -> float:
        props = self._slide.properties
        if "openslide.mpp-x" in props:
            return float(props["openslide.mpp-x"])
        unit = props.get("tiff.ResolutionUnit", "").lower()
        if "tiff.XResolution" in props and unit in ("centimeter", "inch"):
            return (1e4 if unit == "centimeter" else 25400) / float(props["tiff.XResolution"])
        raise ValueError(f"{self.path}: no pixel size (openslide.mpp-x or TIFF resolution)")


# --------------------------------------------------------------------------- OME-TIFF

def _ome_pixels(description):
    """(SizeC, PhysicalSizeX in um or None) of the first OME image."""
    try:
        root = ET.fromstring(description)
    except ET.ParseError:
        return 3, None
    pixels = next((e for e in root.iter() if e.tag.split("}")[-1] == "Pixels"), None)
    if pixels is None:
        return 3, None
    size_c = int(pixels.get("SizeC", 3))
    size = pixels.get("PhysicalSizeX")
    if size is None:
        return size_c, None
    unit = pixels.get("PhysicalSizeXUnit", "µm")
    if unit not in _UM_PER_UNIT:
        raise ValueError(f"unknown OME PhysicalSizeXUnit {unit!r}")
    return size_c, float(size) * _UM_PER_UNIT[unit]


class OmeTiffSlide:
    def __init__(self, path):
        import pyvips
        self.path = str(path)
        first = pyvips.Image.new_from_file(self.path, page=0, access="random")
        fields = first.get_fields()
        description = first.get("image-description") if "image-description" in fields else ""
        size_c, self._mpp = _ome_pixels(description)
        self._channels = [0, 1, 2] if first.bands == 1 and size_c >= 3 else [0]   # planar RGB
        n_pages = first.get("n-pages") if "n-pages" in fields else 1
        n_subifds = first.get("n-subifds") if "n-subifds" in fields else 0
        width, height = first.width, first.height
        # each level: the pyvips load arguments of its first channel
        self._levels = [{"page": 0}]
        if n_subifds:
            self._levels += [{"page": 0, "subifd": i} for i in range(n_subifds)]
        else:                                  # pages of decreasing size after the full-resolution planes
            for page in range(len(self._channels), n_pages, len(self._channels)):
                image = pyvips.Image.new_from_file(self.path, page=page, access="random")
                if image.width >= width or image.height >= height:
                    break                      # not a reduced level: next series, label, macro
                self._levels.append({"page": page})
                width, height = image.width, image.height
        self._images = {}
        self.level_dimensions = tuple((self._open(i)[0].width, self._open(i)[0].height)
                                      for i in range(len(self._levels)))
        self.dimensions = self.level_dimensions[0]
        self.level_count = len(self._levels)
        self.level_downsamples = tuple(self.dimensions[0] / w for w, _ in self.level_dimensions)
        self.properties = {"openslide.mpp-x": str(self._mpp)} if self._mpp else {}

    def _open(self, level):
        """The level as a list of pyvips images (one per channel page)."""
        if level not in self._images:
            import pyvips
            args = self._levels[level]
            self._images[level] = [pyvips.Image.new_from_file(self.path, access="random",
                                                              **{**args, "page": args["page"] + c})
                                   for c in self._channels]
        return self._images[level]

    @property
    def mpp(self) -> float:
        if self._mpp is None:
            raise ValueError(f"{self.path}: no PhysicalSizeX in the OME-XML")
        return self._mpp

    def get_best_level_for_downsample(self, downsample):
        below = [i for i, d in enumerate(self.level_downsamples) if d <= downsample * 1.0001]
        return max(below, key=lambda i: self.level_downsamples[i]) if below else 0

    def read_region(self, location, level, size):
        """RGBA PIL image; `location` in level-0 pixels, `size` in level pixels; transparent off-slide."""
        ds = self.level_downsamples[level]
        w, h = size
        x0, y0 = int(np.floor(location[0] / ds)), int(np.floor(location[1] / ds))
        out = np.zeros((h, w, 4), np.uint8)
        lw, lh = self.level_dimensions[level]
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w, lw), min(y0 + h, lh)
        if cx1 > cx0 and cy1 > cy0:
            planes = [im.crop(cx0, cy0, cx1 - cx0, cy1 - cy0) for im in self._open(level)]
            region = planes[0] if len(planes) == 1 else planes[0].bandjoin(planes[1:])
            out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = _to_rgba(region)
        return Image.fromarray(out, "RGBA")


def _to_rgba(image):
    if image.format == "ushort":
        image = image >> 8
    elif image.format not in ("uchar", "char"):
        image = image * (255.0 / max(image.max(), 1e-12))
    a = image.cast("uchar").numpy()
    a = a[..., None] if a.ndim == 2 else a
    if a.shape[2] in (1, 2):                   # grey (+ alpha)
        a = np.concatenate([a[..., :1].repeat(3, 2), a[..., 1:]], 2)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], 2)
    return a[..., :4]


# --------------------------------------------------------------------------- optical scan

def read_scan(path, grey=False) -> np.ndarray:
    """The scan at full resolution, (h, w) uint8 if grey else (h, w, 3) RGB. OpenCV first, as
    the study did (it reads the LZW TIFFs of the instrument); tifffile for what OpenCV cannot
    read, and for OME-TIFF (OpenCV would read a planar one's first channel as grey)."""
    import cv2
    if not is_ome_tiff(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)
        if image is not None:
            return image if grey else image[..., ::-1].copy()
    import tifffile
    try:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            a = series.levels[0].asarray()
            axes = series.levels[0].axes
    except Exception as e:
        raise IOError(f"cannot read {path}: {e}") from e
    keep = [i for i, ax in enumerate(axes) if ax in "YXSC"]
    a = a[tuple(slice(None) if i in keep else 0 for i in range(a.ndim))]
    axes = "".join(ax for ax in axes if ax in "YXSC")
    a = np.moveaxis(a, [axes.index("Y"), axes.index("X")], [0, 1])
    a = a.reshape(a.shape[0], a.shape[1], -1)
    if a.dtype != np.uint8:
        a = (a / max(float(a.max()), 1e-12) * 255).astype(np.uint8)
    a = a[..., :3] if a.shape[2] >= 3 else a[..., :1].repeat(3, 2)
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if grey else np.ascontiguousarray(a)
