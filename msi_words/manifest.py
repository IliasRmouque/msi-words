"""The cohort: one row per slide, with the five input files.

Columns
    slide       slide id (any string; used for file names)
    patient     patient id: all slides of a patient fall in the same fold
    campaign    MSI acquisition campaign (only needed for leave-one-campaign-out)
    imzml       MSI data (.imzML, with its .ibd next to it)
    mis         FlexImaging method file holding the acquisition polygon (.mis)
    scan        optical scan of the slide taken by the MSI instrument (.tif), aligned with the .mis
    he          H&E whole-slide image, stained after MSI on the same section (.svs)
    annotation  Aperio ImageScope annotation of the H&E (.xml), may be empty

Relative paths are resolved against --data-root.

`build_from_folders` writes a manifest from the folder layout the study used,
<root>/<slide>/MALDI/{*.imzML, *.mis, *.tif} and <root>/<slide>/WSI/{*.svs, *.xml},
with the file choice rules of the study: the shortest .imzML, .mis and .tif name; the H&E
is the .svs named like an annotation .xml, otherwise the one whose name ends in _HE / _HES;
the annotation is the .xml named like the H&E, else <slide>.xml. Check the result: when a
folder holds several candidates, edit the manifest by hand.
"""

import os
import re
from pathlib import Path

import pandas as pd

from . import config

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


def install(source, data_root=None):
    """Copy the manifest into the work directory with absolute paths, and check the files."""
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
    config.manifest_path().parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.manifest_path(), index=False)
    return table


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
        mis = _shortest([p for p in maldi.iterdir() if p.suffix == ".mis"])
        scan = _shortest([p for p in maldi.iterdir() if p.suffix.lower() == ".tif"])
        xmls = sorted(p for p in wsi.iterdir() if p.suffix == ".xml")
        svs = sorted(p for p in wsi.iterdir() if p.suffix == ".svs")
        # the annotated H&E: an .svs with an .xml of the same name; else the _HE / _HES slide
        he = next((x.with_suffix(".svs") for x in xmls if x.with_suffix(".svs").exists()), None)
        if he is None:
            he = next((p for p in svs if re.search(r"(?:^|_)HES?(?:_\d+)?$", p.stem, re.I)), None)
        # its annotation: the .xml named like it, else <slide>.xml, else the only .xml
        annotation = next((x for x in xmls if he is not None and x.stem == he.stem), None) \
            or next((x for x in xmls if x.stem == folder.name), None) or (xmls[0] if len(xmls) == 1 else None)
        if not (imzml and mis and scan and he):
            print(f"  {folder.name}: skipped (missing imzML, mis, tif or svs)")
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


