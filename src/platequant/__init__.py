"""Count and classify colonies on plate photographs.

Segmentation is colour-blind on purpose: colonies are found by lightness, then
described by colour, so an assay can never bias which colonies exist.
"""
__version__ = "0.1.0"

from .assays import ASSAYS, Assay
from .detect import Plate, detect_plate
from .measure import measure
from .segment import SegmentParams, segment

__all__ = ["ASSAYS", "Assay", "Plate", "SegmentParams",
           "detect_plate", "measure", "segment", "__version__"]
