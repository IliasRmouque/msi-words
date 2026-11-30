"""The cohort: one row per slide, with the five input files.

Columns
    slide       slide id (any string; used for file names)
    patient     patient id: all slides of a patient fall in the same fold
    campaign    MSI acquisition campaign (only needed for leave-one-campaign-out)
    imzml       MSI data (.imzML, with its .ibd next to it)
    mis         acquisition polygon on the scan, in scan pixels: FlexImaging method file
                (.mis), or GeoJSON / Aperio XML / ASAP XML
    scan        optical scan of the slide taken by the MSI instrument (.tif, or any image
                OpenCV or tifffile reads, OME-TIFF included), aligned with the polygon
    he          H&E whole-slide image, stained after MSI on the same section: any OpenSlide
                format (.svs, .ndpi, .mrxs, .scn, ...) or OME-TIFF
    annotation  annotation of the H&E in level-0 pixels, may be empty: Aperio ImageScope
                XML, ASAP XML or GeoJSON (QuPath)

Relative paths are resolved against --data-root.

`build_from_folders` writes a manifest from the folder layout the study used,
<root>/<slide>/MALDI/{*.imzML, *.mis, *.tif} and <root>/<slide>/WSI/{*.svs, *.xml},
with the file choice rules of the study: the shortest .imzML, .mis and .tif name; the H&E
is the slide named like an annotation, otherwise the one whose name ends in _HE / _HES;
the annotation is the one named like the H&E, else <slide>.xml / .geojson. Other formats
are picked up the same way: a .geojson polygon in MALDI/ when there is no .mis, any
whole-slide format of `slides.SLIDE_SUFFIXES` and .geojson / .json annotations in WSI/
(an .svs is preferred when several slides share a name). Check the result: when a
folder holds several candidates, edit the manifest by hand.
"""

import os
import re
import shutil
from pathlib import Path

import pandas as pd

from . import config, slides

COLUMNS = ("slide", "patient", "campaign", "imzml", "mis", "scan", "he", "annotation")
FILES = ("imzml", "mis", "scan", "he", "annotation")


def load(path=None, data_root=None) -> pd.DataFrame:
    path = Path(path) if path else config.manifest_path()
    table = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in COLUMNS if c not in table.columns]
    if "campaign" in missing:
        table["campaign"] = ""
        missing.remove("campaign")
    if "patient" in missing:
        table["patient"] = table.slide.str.split("-").str[0]
        missing.remove("patient")
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    root = Path(data_root) if data_root else path.parent
    for column in FILES:
        table[column] = [os.path.normpath(os.path.join(root.absolute(), p)) if p and not os.path.isabs(p) else p
                         for p in table[column]]
    return table[list(COLUMNS)]


def install(source, data_root=None, classes=None):
    """Copy the manifest into the work directory with absolute paths, and check the files.
    `classes`: a class file (annotations.read_class_map) mapping region names onto the three
    classes, copied to work/classes.csv; without it, the study's region names apply."""
    table = load(source, data_root)
    problems = []
    for row in table.itertuples():
        for column in FILES:
            value = getattr(row, column)
            if column == "annotation" and not value:
                continue
            if not value or not Path(value).exists():
                problems.append(f"{row.slide}: {column} not found ({value or 'empty'})")
        if row.imzml and not Path(row.imzml).with_suffix(".ibd").exists():
            problems.append(f"{row.slide}: no .ibd next to {row.imzml}")
    if problems:
        raise FileNotFoundError("\n".join(problems))
    from . import annotations
    mapping = annotations.read_class_map(classes) if classes else None     # check it before installing
    config.manifest_path().parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.manifest_path(), index=False)
    target = annotations.class_map_path()
    if classes:
        shutil.copyfile(classes, target)
        names = _region_names(table)
        unknown = sorted(n for n in names if n.lower() not in mapping)
        print(f"class file: {len(mapping) - 1} names -> {target}")
        if unknown:
            print(f"  region names not in the class file (left out of the evaluation): {', '.join(unknown)}")
    elif target.exists():
        target.unlink()
        print(f"no --classes: removed {target}, the study's region names apply")
    return table


def _region_names(table):
    from . import annotations
    names = set()
    for path in table.annotation:
        if path:
            names.update(name.strip() for name, _ in annotations.read_regions(path))
    return names


def slide_row(slide):
    table = load()
    return table[table.slide == slide].iloc[0]


def _shortest(files):
    return sorted(files, key=lambda p: (len(p.name), p.name))[0] if files else None


def build_from_folders(root, out, metadata=None):
    """Manifest from <root>/<slide>/{MALDI,WSI}. `metadata`: optional CSV with columns
    sample, acquisition_date; the campaign is then the year, except that February and
    December 2024 are campaigns of their own (four campaigns in the study)."""
    root = Path(root)
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        maldi, wsi = folder / "MALDI", folder / "WSI"
        if not maldi.is_dir() or not wsi.is_dir():
            continue
        imzml = _shortest([p for p in maldi.iterdir() if p.suffix == ".imzML"])
        mis = _shortest([p for p in maldi.iterdir() if p.suffix == ".mis"]) \
            or _shortest([p for p in maldi.iterdir() if p.suffix.lower() == ".geojson"])
        scan = _shortest([p for p in maldi.iterdir() if p.suffix.lower() == ".tif"]) \
            or _shortest([p for p in maldi.iterdir() if p.name.lower().endswith((".tiff", ".ome.tif", ".ome.tiff"))])
        files = sorted(wsi.iterdir())
        notes = [p for p in files if p.suffix.lower() in (".xml", ".geojson", ".json")]
        # .svs first, so the study's choice is unchanged when several slides share a name
        wsis = sorted((p for p in files if p.name.lower().endswith(slides.SLIDE_SUFFIXES)),
                      key=lambda p: (p.suffix.lower() != ".svs", p.name))
        # the annotated H&E: a slide named like an annotation; else the _HE / _HES slide
        he = next((w for x in notes for w in wsis if slides.stem(w) == slides.stem(x)), None)
        if he is None:
            he = next((p for p in wsis if re.search(r"(?:^|_)HES?(?:_\d+)?$", slides.stem(p), re.I)), None)
        # its annotation: the one named like it, else <slide>.xml / .geojson, else the only one
        annotation = next((x for x in notes if he is not None and slides.stem(x) == slides.stem(he)), None) \
            or next((x for x in notes if slides.stem(x) == folder.name), None) or (notes[0] if len(notes) == 1 else None)
        if not (imzml and mis and scan and he):
            print(f"  {folder.name}: skipped (missing imzML, polygon, scan or H&E)")
            continue
        rows.append({"slide": folder.name, "patient": folder.name.split("-")[0], "campaign": "",
                     "imzml": imzml, "mis": mis, "scan": scan, "he": he, "annotation": annotation or ""})
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    if metadata:
        meta = pd.read_csv(metadata).set_index("sample")
        table["campaign"] = [campaign_label(meta.acquisition_date.get(s)) for s in table.slide]
    table.to_csv(out, index=False)
    return table


def campaign_label(date):
    if date is None or date != date:
        return ""
    date = pd.Timestamp(date)
    month = date.strftime("%Y-%m")
    return month if month in ("2024-02", "2024-12") else str(date.year)


