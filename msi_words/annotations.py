"""Pathologist annotations: Aperio XML polygons on the H&E, and the three study classes.

A pixel's annotation term is the names of every region containing it, joined by ", "
in file order ("fnt", non-tumoural liver, when it is in none). The three classes are
non-tumoural liver (NTL, written FNT in the files), CCA ("cck"/"cca") and HCC ("chc");
pixels in several regions, grey zones, unspecified tumour or vascular invasion are left
out of the evaluation (class -1).
"""

import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Polygon

CLASS_NAMES = ("NTL", "CCA", "HCC")
_CLASS_CODES = {"fnt": 0, "cck": 1, "cca": 1, "chc": 2}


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
    return np.array([", ".join(t) if t else "fnt" for t in terms], dtype=object)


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


def three_class(terms) -> np.ndarray:
    """Index into CLASS_NAMES, or -1 for pixels without a usable class."""
    return np.array([_CLASS_CODES.get(clean_term(t), -1) for t in terms], dtype=np.int8)
