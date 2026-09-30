"""Find colonies on a plate.

Colonies of every colour sit brighter than the agar, so a single lightness
threshold recovers all of them at once and the dark marker writing on the lid
falls below it for free. Colour is never used to FIND a colony, only to
describe one (see measure.py) -- otherwise the segmentation would be biased
towards whichever class the assay is looking for, and a red/white or GFP
comparison would be circular.

Size limits are derived per plate from the typical colony ON THAT PLATE rather
than fixed in pixels. Photographs differ in resolution and in how much of the
frame the plate fills, so a fixed pixel cut means a different physical size on
each image, and it silently drops the small colonies -- which, for a pigment
assay, are disproportionately one class.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from .detect import Plate


@dataclass(frozen=True)
class SegmentParams:
    inner: float = 0.87        # fraction of plate radius analysed
    min_frac: float = 0.35     # of the typical colony diameter
    max_frac: float = 3.0
    dist_frac: float = 0.60    # watershed peak separation
    ecc_max: float = 0.85      # colonies are round
    sol_min: float = 0.88
    streak_minor: float = 0.8  # lid scratches / condensation: long and thin
    streak_major: float = 3.0


@dataclass
class Segmentation:
    labels: np.ndarray
    plate_mask: np.ndarray
    foreground: np.ndarray
    colony_diam_px: float


def _background(l8: np.ndarray) -> np.ndarray:
    """Slowly varying illumination, estimated by a heavily blurred downscale."""
    h, w = l8.shape
    s = cv2.resize(l8, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    s = cv2.medianBlur(s, 31).astype(np.float32)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


def typical_colony_diameter(fg: np.ndarray) -> float:
    """Median diameter of the round, isolated blobs.

    Merged clumps and streaks are excluded by shape, so this tracks the size of
    a SINGLE colony regardless of image resolution.
    """
    comp, _ = ndi.label(fg)
    d = [p.equivalent_diameter_area for p in regionprops(comp)
         if p.area > 20 and p.solidity > 0.90 and p.eccentricity < 0.70]
    if not d:
        raise RuntimeError(
            "could not estimate colony size: no round isolated blobs found. "
            "The plate may be empty, out of focus, or wrongly located.")
    return float(np.median(d))


def segment(bgr: np.ndarray, plate: Plate, p: SegmentParams = SegmentParams()) -> Segmentation:
    x, y, r = plate.x, plate.y, plate.r
    h, w = bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= (p.inner * r) ** 2

    l8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    flat = l8.astype(np.float32) - _background(l8)
    thr = cv2.threshold(np.clip(flat[mask] + 128, 0, 255).astype(np.uint8),
                        0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] - 128
    fg = (flat > thr) & mask
    fg = ndi.binary_fill_holes(ndi.binary_opening(fg, np.ones((3, 3)), iterations=1))

    # Remove long thin bright structures BEFORE splitting. Watershed would
    # otherwise chop a streak into round-ish fragments that pass the per-object
    # shape filter below and get counted as pale colonies.
    diam = typical_colony_diameter(fg)
    comp, ncomp = ndi.label(fg)
    drop = np.zeros(ncomp + 1, bool)
    for prop in regionprops(comp):
        if (prop.axis_minor_length < p.streak_minor * diam
                and prop.axis_major_length > p.streak_major * diam):
            drop[prop.label] = True
    fg &= ~drop[comp]

    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=max(3, int(p.dist_frac * diam)),
                           labels=fg, exclude_border=False)
    mk = np.zeros(fg.shape, dtype=np.int32)
    mk[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return Segmentation(watershed(-dist, mk, mask=fg), mask, fg, diam)


def overlay_colonies(bgr: np.ndarray, seg: Segmentation):
    """Diagnostic: every accepted colony outline drawn on the photograph."""
    vis = bgr.copy()
    lbl = seg.labels
    edges = (ndi.maximum_filter(lbl, 3) != ndi.minimum_filter(lbl, 3)) & (lbl > 0)
    vis[edges] = (0, 255, 0)
    return vis
