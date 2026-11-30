"""Unit tests of the pure parts of the pipeline (no data, no GPU needed).

    python -m pytest tests
"""

import numpy as np
import pytest
from scipy import ndimage as ndi

from msi_words import annotations, config, learn, preprocess, registration, slides


# --------------------------------------------------------------------------- MSI loading

def _write_imzml(path, coords, mz, intensities):
    from pyimzml.ImzMLWriter import ImzMLWriter
    with ImzMLWriter(str(path), mode="continuous", mz_dtype=np.float64, intensity_dtype=np.float32) as writer:
        for (x, y), spectrum in zip(coords, intensities):
            writer.addSpectrum(mz, spectrum, (int(x), int(y), 1))


def _reference_binning(coords, mz, intensities, tophat, radius, sigma):
    """The study's loader, in memory: top-hat, 2-D Gaussian convolution, max per nominal mass."""
    nx, ny = coords[:, 0].max(), coords[:, 1].max()
    img = np.zeros((ny, nx, len(mz)), np.float32)
    img[coords[:, 1] - 1, coords[:, 0] - 1] = intensities
    img = ndi.white_tophat(img.reshape(-1, len(mz)), size=(1, tophat)).reshape(img.shape)
    x = np.linspace(-radius, radius, 2 * radius + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    k2 = np.outer(k, k)
    k2 /= k2.sum()
    img = ndi.convolve(img, k2[:, :, None], mode="constant", cval=0.0)
    nominal = mz.astype(int)
    masses = np.unique(nominal)
    pooled = np.stack([img[:, :, nominal == m].max(2) for m in masses], axis=2)
    return pooled[coords[:, 1] - 1, coords[:, 0] - 1], masses


def test_binning_matches_in_memory_reference(tmp_path, monkeypatch):
    from msi_words import msi
    monkeypatch.setattr(config, "WORK", tmp_path)
    monkeypatch.setattr(msi, "_xp", lambda: (np, ndi))
    rng = np.random.default_rng(0)
    grid = [(x, y) for y in range(1, 9) for x in range(1, 12)]
    coords = np.array([c for c in grid if rng.random() > 0.15])        # irregular acquisition area
    mz = np.sort(rng.uniform(600, 612, 700))
    intensities = rng.gamma(2, 1, (len(coords), len(mz))).astype(np.float32) + np.linspace(0, 3, len(mz))
    _write_imzml(tmp_path / "s.imzML", coords, mz, intensities)
    msi.bin_imzml(tmp_path / "s.imzML", "s", block_bins=150)            # several blocks
    out, xy, masses = msi.load("s", mmap=False)
    ref, ref_masses = _reference_binning(coords, mz, intensities, 50, 9, 1.0)
    assert (masses == ref_masses).all()
    assert (xy.x.values == coords[:, 0]).all() and (xy.y.values == coords[:, 1]).all()
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- registration

def test_msi_to_scan_matrix_maps_extremes_onto_polygon():
    x, y = np.meshgrid(np.arange(3, 21), np.arange(5, 15))
    polygon = np.array([[100, 200], [100 + 17 * 38, 200], [100 + 17 * 38, 200 + 9 * 40], [100, 200 + 9 * 40]], float)
    M = registration.msi_to_scan_matrix(x.ravel(), y.ravel(), polygon)
    corners = registration.apply(M, [2, 19], [4, 13])                  # (x - 1, y - 1) of the extremes
    np.testing.assert_allclose(corners, [[100, 200], [746, 560]])
    assert M[0, 1] == M[1, 0] == 0


def test_grid_spacing_of_a_rigid_map():
    x, y = np.meshgrid(np.arange(10), np.arange(8))
    x, y = x.ravel(), y.ravel()
    angle = 0.3
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * 380
    he = np.c_[x, y] @ R.T + [5000, 7000]
    step, resid = registration.grid_spacing(x, y, he, 0.263)
    np.testing.assert_allclose(step, 380 * 0.263)
    assert resid < 1e-6


# --------------------------------------------------------------------------- annotations

def test_label_points_and_classes(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text("""<Annotations>
      <Annotation Name="CHC" LineColor="1"><Regions><Region><Vertices>
        <Vertex X="0" Y="0"/><Vertex X="10" Y="0"/><Vertex X="10" Y="10"/><Vertex X="0" Y="10"/>
      </Vertices></Region></Regions></Annotation>
      <Annotation Name="tumeur" LineColor="2"><Regions><Region><Vertices>
        <Vertex X="5" Y="5"/><Vertex X="20" Y="5"/><Vertex X="20" Y="20"/><Vertex X="5" Y="20"/>
      </Vertices></Region></Regions></Annotation>
    </Annotations>""")
    regions = annotations.read_aperio_xml(xml)
    terms = annotations.label_points([[1, 1], [7, 7], [15, 15], [30, 30], [10, 3]], regions)
    assert list(terms) == ["CHC", "CHC, tumeur", "tumeur", "fnt", "CHC"]   # boundary counts as inside
    assert list(annotations.three_class(terms)) == [2, 2, -1, 0, 2]
    assert annotations.three_class(["cck", "CCA", "zone grise", "fnt, iv"]).tolist() == [1, 1, -1, -1]


_SQUARES = [("CHC", [(0, 0), (10, 0), (10, 10), (0, 10)]), ("tumeur", [(5, 5), (20, 5), (20, 20), (5, 20)])]


def _aperio(path):
    body = "".join(f'<Annotation Name="{n}"><Regions><Region><Vertices>'
                   + "".join(f'<Vertex X="{x}" Y="{y}"/>' for x, y in pts)
                   + "</Vertices></Region></Regions></Annotation>" for n, pts in _SQUARES)
    path.write_text(f"<Annotations>{body}</Annotations>")
    return path


def _geojson(path, collection=True):
    import json
    features = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [pts + pts[:1]]},
                 "properties": {"classification": {"name": n}, "objectType": "annotation"}} for n, pts in _SQUARES]
    features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [1, 1]}, "properties": {}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features} if collection else features))
    return path


def _asap(path):
    body = "".join(f'<Annotation Name="Annotation {i}" Type="Polygon" PartOfGroup="{n}"><Coordinates>'
                   + "".join(f'<Coordinate Order="{k}" X="{x}" Y="{y}"/>' for k, (x, y) in enumerate(pts))
                   + "</Coordinates></Annotation>" for i, (n, pts) in enumerate(_SQUARES))
    path.write_text(f"<ASAP_Annotations><Annotations>{body}</Annotations><AnnotationGroups/></ASAP_Annotations>")
    return path


@pytest.mark.parametrize("writer", [_aperio, _geojson, lambda p: _geojson(p, collection=False), _asap])
def test_annotation_formats_agree(tmp_path, writer):
    regions = annotations.read_regions(writer(tmp_path / "a.annotation"))     # format sniffed from content
    terms = annotations.label_points([[1, 1], [7, 7], [15, 15], [30, 30]], regions)
    assert list(terms) == ["CHC", "CHC, tumeur", "tumeur", "fnt"]


def test_geojson_keeps_holes(tmp_path):
    import json
    ring = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    hole = [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]
    (tmp_path / "a.geojson").write_text(json.dumps({"type": "MultiPolygon", "coordinates": [[ring, hole]]}))
    terms = annotations.label_points([[1, 1], [5, 5]], annotations.read_regions(tmp_path / "a.geojson"))
    assert list(terms) == ["", "fnt"]


def test_acquisition_polygon_from_mis_or_geojson(tmp_path):
    import json
    mis = tmp_path / "a.mis"
    mis.write_text("<ImagingSequence><Area Name='R00'><Point>100,200</Point><Point>746,200</Point>"
                   "<Point>746,560</Point><Point>100,560</Point></Area></ImagingSequence>")
    geo = tmp_path / "a.geojson"
    geo.write_text(json.dumps({"type": "Feature", "properties": {"name": "MSI"}, "geometry": {
        "type": "Polygon", "coordinates": [[[100, 200], [746, 200], [746, 560], [100, 560], [100, 200]]]}}))
    a, b = registration.acquisition_polygon(mis), registration.acquisition_polygon(geo)
    np.testing.assert_array_equal(a.min(0), b.min(0))
    np.testing.assert_array_equal(a.max(0), b.max(0))


def test_class_file(tmp_path):
    path = tmp_path / "classes.csv"
    path.write_text("name,class\nTumor HCC,HCC\n Cholangio ,cca\nNormal,NTL\nTumor,generic\nNecrosis,exclude\n"
                    "Stroma,\n<outside>,exclude\n")
    mapping = annotations.read_class_map(path)
    terms = ["tumor hcc", "Cholangio", "Normal", "Tumor", "Necrosis", "Stroma", "Unknown", "fnt",
             "Tumor HCC, Tumor", "Tumor, Cholangio", "Tumor HCC, Tumor HCC", "Tumor HCC, Cholangio",
             "Normal, Necrosis", "Tumor HCC, Unknown"]
    assert annotations.three_class(terms, mapping).tolist() == [2, 1, 0, -1, -1, -1, -1, -1,
                                                                2, 1, 2, -1, -1, -1]
    path.write_text("name,class\nTumor,carcinoma\n")
    with pytest.raises(ValueError, match="line 2"):
        annotations.read_class_map(path)


def test_class_file_installed_with_the_manifest(tmp_path, monkeypatch):
    from msi_words import manifest
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    for name in ("a.imzML", "a.ibd", "a.mis", "a.tif", "a.svs"):
        (tmp_path / name).write_text("")
    geo = tmp_path / "a.geojson"
    _geojson(geo)
    (tmp_path / "m.csv").write_text("slide,patient,imzml,mis,scan,he,annotation\n"
                                    "a,p,a.imzML,a.mis,a.tif,a.svs,a.geojson\n")
    (tmp_path / "classes.csv").write_text("name,class\nCHC,HCC\n")
    assert annotations.three_class(["CHC", "chc, tumeur"]).tolist() == [2, 2]        # study rules
    manifest.install(tmp_path / "m.csv", classes=tmp_path / "classes.csv")
    assert annotations.three_class(["CHC", "chc, tumeur", "fnt"]).tolist() == [2, -1, 0]
    manifest.install(tmp_path / "m.csv")                                           # back to the study's
    assert annotations.three_class(["chc, tumeur"]).tolist() == [2]


# --------------------------------------------------------------------------- slide formats

def _ome_tiff(path, image, mpp, subifds, planar=False):
    import tifffile
    levels = [image, image[::2, ::2], image[::4, ::4]]
    metadata = {"axes": "CYX" if planar else "YXS", "PhysicalSizeX": mpp, "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": mpp, "PhysicalSizeYUnit": "µm"}
    arr = lambda a: np.moveaxis(a, 2, 0) if planar else a
    kw = dict(tile=(64, 64), photometric="minisblack" if planar else "rgb")
    with tifffile.TiffWriter(path, ome=True, bigtiff=True) as tif:
        if subifds:
            tif.write(arr(levels[0]), subifds=2, metadata=metadata, **kw)
            for level in levels[1:]:
                tif.write(arr(level), subfiletype=1, metadata=None, **kw)
        else:
            tif.write(arr(levels[0]), metadata=metadata, **kw)
            for level in levels[1:]:
                tif.write(arr(level), metadata=None, **kw)


@pytest.mark.parametrize("subifds,planar", [(True, False), (False, False), (True, True)])
def test_ome_tiff_slide(tmp_path, subifds, planar):
    pytest.importorskip("pyvips")
    image = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    path = tmp_path / "he.ome.tif"
    _ome_tiff(path, image, 0.25, subifds, planar)
    slide = slides.open_slide(path)
    assert isinstance(slide, slides.OmeTiffSlide) and slide.mpp == pytest.approx(0.25)
    assert slide.dimensions == (400, 300) and slide.level_count == 3
    np.testing.assert_allclose(slide.level_downsamples, [1, 2, 4])
    assert slide.get_best_level_for_downsample(3) == 1
    region = np.asarray(slide.read_region((390, 100), 0, (20, 10)))       # half off the right edge
    np.testing.assert_array_equal(region[:, :10, :3], image[100:110, 390:400])
    assert (region[:, :10, 3] == 255).all() and (region[:, 10:, 3] == 0).all()
    low = np.asarray(slide.read_region((40, 80), 1, (30, 20)))
    np.testing.assert_array_equal(low[..., :3], image[::2, ::2][40:60, 20:50])
    assert slides.stem(path) == "he"


def test_scan_from_ome_tiff_planar(tmp_path):
    image = np.random.default_rng(1).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    path = tmp_path / "scan.ome.tif"
    _ome_tiff(path, image, 5.0, subifds=True, planar=True)
    np.testing.assert_array_equal(slides.read_scan(path), image)


# --------------------------------------------------------------------------- grid filters

def test_gaussian_smooth_keeps_constants_and_edges():
    x, y = np.meshgrid(np.arange(6), np.arange(4))
    x, y = x.ravel(), y.ravel()
    keep = (x + y) % 5 != 0                                             # holes in the grid
    values = np.full((keep.sum(), 3), 2.5, np.float32)
    np.testing.assert_allclose(preprocess.gaussian_smooth(x[keep], y[keep], values, 1.0), 2.5, rtol=1e-6)
    ramp = x[keep, None].astype(np.float32)
    assert np.allclose(preprocess.gaussian_smooth(x[keep], y[keep], ramp, 0), ramp)


def test_destripe_removes_row_bands_only():
    x, y = np.meshgrid(np.arange(120), np.arange(60))
    x, y = x.ravel(), y.ravel()
    slow = (y / 60.0)[:, None]
    band = (np.sin(2 * np.pi * y / 4))[:, None]
    out = preprocess.row_destripe(x, y, (slow + band).astype(np.float32), 25, 6.0)
    inner = (x > 30) & (x < 90) & (y > 15) & (y < 45)
    np.testing.assert_allclose(out[inner], slow[inner], atol=0.02)


# --------------------------------------------------------------------------- learning

def test_patient_folds_keep_patients_together():
    patients = np.repeat([f"p{i}" for i in range(11)], [1, 2, 3, 1, 1, 2, 4, 1, 2, 1, 3])
    folds = learn.patient_folds(patients, 5, seed=0)
    for p in np.unique(patients):
        assert len(set(folds[patients == p])) == 1
    assert sorted(set(folds)) == list(range(5))


def test_slide_stats_cka_equals_direct_linear_cka():
    pytest.importorskip("torch")
    from msi_words.part_a import SlideStats
    rng = np.random.default_rng(1)
    sizes = [40, 25, 60, 35]
    slide = np.repeat(np.arange(4), sizes)
    a = rng.normal(size=(sum(sizes), 6)) + slide[:, None] * 0.5
    b = a @ rng.normal(size=(6, 4)) + rng.normal(size=(sum(sizes), 4))
    stats = SlideStats({"a": a.astype(np.float32), "b": b.astype(np.float32)}, slide, 4)

    def direct(w):
        rows = np.repeat(np.arange(len(slide)), np.round(w[slide]).astype(int))
        x, y = a[rows] - a[rows].mean(0), b[rows] - b[rows].mean(0)
        return np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))
    for w in (np.ones(4), np.array([2.0, 0, 1, 3])):
        assert stats.cka("a", "b", w) == pytest.approx(direct(w), rel=1e-4)
