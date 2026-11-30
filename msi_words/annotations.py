"""Pathologist annotations: polygons on the H&E, and the three study classes.

`read_regions` reads, in H&E level-0 pixels:
  * Aperio ImageScope XML  (<Annotations><Annotation Name=...><Regions><Region><Vertices>);
    the region name is the Annotation's Name
  * ASAP XML               (<ASAP_Annotations>); the name is PartOfGroup, else Name
  * GeoJSON (QuPath, ...)  a FeatureCollection, a Feature, a list of Features or a bare
    geometry; Polygon / MultiPolygon (holes kept); the name is properties.classification
    (.name), else properties.name. Other geometries (points, lines) are ignored.

A pixel's annotation term is the names of every region containing it, joined by ", "
in file order ("fnt", non-tumoural liver, when it is in none). The three classes are
non-tumoural liver (NTL, written FNT in the files), CCA ("cck"/"cca") and HCC ("chc");
pixels in several regions, grey zones, unspecified tumour or vascular invasion are left
out of the evaluation (class -1).

Other region names: a class file (`manifest --classes FILE`, installed as
work/classes.csv) maps them onto the three classes, see `read_class_map`. Without it, the
study's names and rules above apply.
"""

import csv
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import config

CLASS_NAMES = ("NTL", "CCA", "HCC")
_CLASS_CODES = {"fnt": 0, "cck": 1, "cca": 1, "chc": 2}
OUTSIDE = "fnt"                    # annotation term of a pixel in no region
OUTSIDE_KEY = "<outside>"          # its row in a class file
EXCLUDE, GENERIC = -1, -2
_CLASS_VALUES = {**{c.lower(): i for i, c in enumerate(CLASS_NAMES)}, "": EXCLUDE, "exclude": EXCLUDE,
                 "generic": GENERIC}


def _is_json(path):
    if str(path).lower().endswith((".geojson", ".json")):
        return True
    with open(path, "rb") as f:
        return f.read(64).lstrip()[:1] in (b"{", b"[")


def read_regions(path):
    """[(region name, Polygon)] in file order from Aperio XML, ASAP XML or GeoJSON."""
    if _is_json(path):
        return read_geojson(path)
    root = ET.parse(path).getroot()
    if root.tag == "ASAP_Annotations":
        return read_asap_xml(path)
    if root.find(".//Annotation//Region") is not None or root.tag == "Annotations":
        return read_aperio_xml(path)
    raise ValueError(f"{path}: not an Aperio or ASAP annotation XML")


def read_geojson(path):
    with open(path) as f:
        data = json.load(f)
    regions = []

    def name_of(properties):
        properties = properties or {}
        c = properties.get("classification")
        if isinstance(c, dict) and c.get("name"):
            return str(c["name"])
        if isinstance(c, str) and c:
            return c
        return str(properties.get("name") or properties.get("label") or "")

    def add(geometry, name):
        if not geometry:
            return
        kind = geometry.get("type")
        if kind == "Polygon":
            rings = geometry["coordinates"]
            if rings and len(rings[0]) >= 3:
                regions.append((name, Polygon(rings[0], rings[1:])))
        elif kind == "MultiPolygon":
            for rings in geometry["coordinates"]:
                add({"type": "Polygon", "coordinates": rings}, name)
        elif kind == "GeometryCollection":
            for g in geometry["geometries"]:
                add(g, name)

    def visit(obj):
        if isinstance(obj, list):
            for o in obj:
                visit(o)
        elif obj.get("type") == "FeatureCollection":
            visit(obj["features"])
        elif obj.get("type") == "Feature":
            add(obj.get("geometry"), name_of(obj.get("properties")))
        else:
            add(obj, "")

    visit(data)
    return regions


def read_asap_xml(path):
    regions = []
    for annotation in ET.parse(path).getroot().iter("Annotation"):
        if annotation.get("Type", "Polygon") in ("Dot", "PointSet"):
            continue
        group = annotation.get("PartOfGroup", "")
        name = group if group and group != "None" else annotation.get("Name", "")
        coords = sorted(annotation.iter("Coordinate"), key=lambda c: float(c.get("Order", 0)))
        points = [(float(c.get("X").replace(",", ".")), float(c.get("Y").replace(",", "."))) for c in coords]
        if len(points) >= 3:
            regions.append((name, Polygon(points)))
    return regions


def read_aperio_xml(path):
    """[(region name, Polygon)] in file order, coordinates in H&E level-0 pixels."""
    regions = []
    for annotation in ET.parse(path).getroot().iter("Annotation"):
        name = annotation.attrib["Name"]
        for region in annotation.iter("Region"):
            points = [(float(v.attrib["X"]), float(v.attrib["Y"])) for v in region.iter("Vertex")]
            if len(points) >= 3:
                regions.append((name, Polygon(points)))
    return regions


def label_points(xy, regions):
    """Annotation term of each point (H&E level-0 coordinates)."""
    points = shapely.points(np.asarray(xy, dtype=float))
    terms = [[] for _ in range(len(points))]
    for name, polygon in regions:
        if polygon.is_empty:
            continue
        for i in np.flatnonzero(shapely.intersects(polygon, points)):
            terms[i].append(name)
    return np.array([", ".join(t) if t else OUTSIDE for t in terms], dtype=object)


def clean_term(term) -> str:
    """Several regions: keep the tumour type when one of them is the generic 'tumeur'."""
    term = "" if term is None or term != term else str(term).lower()
    if "," in term:
        if "tumeur" not in term:
            return "multiple"
        if "fibrose" in term:
            return "fibrose"
        if "cck" in term or "cca" in term:
            return "cck"
        if "chc" in term:
            return "chc"
        if "zone grise" in term:
            return "zone grise"
    return term


def read_class_map(path) -> dict:
    """Region name (lower case) -> class code, from a CSV with columns `name,class`:

        name,class
        Tumor HCC,HCC
        Cholangiocarcinoma,CCA
        Normal liver,NTL
        Tumor,generic
        Necrosis,exclude
        <outside>,NTL

    class is NTL, CCA or HCC; `exclude` (or empty) leaves the pixel out of the evaluation;
    `generic` is a label that defers to the other regions under the pixel (the study's
    'tumeur': with 'HCC' it is HCC, alone it is left out). Names are matched without
    regard to case or surrounding spaces; names not in the file are left out.
    `<outside>` is the class of pixels in no region (NTL when not given).
    A pixel in several regions takes their class when, generic ones aside, they all map
    to the same class; otherwise (different classes, or an excluded one) it is left out.
    """
    mapping = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or {"name", "class"} - {c.strip().lower() for c in reader.fieldnames}:
            raise ValueError(f"{path}: needs the columns name,class")
        for i, row in enumerate(reader, start=2):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            if not row["name"]:
                continue
            value = row["class"].lower()
            if value not in _CLASS_VALUES:
                raise ValueError(f"{path}, line {i}: class {row['class']!r} is not one of "
                                 f"{', '.join(CLASS_NAMES)}, exclude, generic")
            if "," in row["name"]:
                raise ValueError(f"{path}, line {i}: region names cannot contain ','")
            mapping[row["name"].lower()] = _CLASS_VALUES[value]
    mapping.setdefault(OUTSIDE_KEY, 0)
    return mapping


def class_map_path():
    return config.work("classes.csv")


_cache = {}


def active_class_map():
    """The work directory's class file, or None for the study's rules."""
    path = class_map_path()
    if not path.exists():
        return None
    key = (str(path), os.path.getmtime(path))
    if key not in _cache:
        _cache.clear()
        _cache[key] = read_class_map(path)
    return _cache[key]


def _mapped_class(term, mapping):
    term = "" if term is None or term != term else str(term)
    if term == OUTSIDE:
        return mapping[OUTSIDE_KEY]
    codes = {mapping.get(name.strip().lower(), EXCLUDE) for name in term.split(",")} - {GENERIC}
    return codes.pop() if len(codes) == 1 else EXCLUDE


def three_class(terms, mapping=None) -> np.ndarray:
    """Index into CLASS_NAMES, or -1 for pixels without a usable class. `mapping`: a
    `read_class_map` result; by default the work directory's class file, else the study's rules."""
    mapping = mapping if mapping is not None else active_class_map()
    if mapping is None:
        return np.array([_CLASS_CODES.get(clean_term(t), -1) for t in terms], dtype=np.int8)
    return np.array([_mapped_class(t, mapping) for t in terms], dtype=np.int8)
