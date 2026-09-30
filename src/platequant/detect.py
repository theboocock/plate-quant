"""Locate the plate in a photograph.

One circle per image: the large circle whose centre sits closest to the frame
centre. That rule is what makes the detector tolerant of partial neighbour
plates at the frame edges and of bright fiducial marks outside the plate, both
of which appear in real rigs.

Detection runs on a downscaled copy because Hough is quadratic in resolution
and the plate edge is a large, low-frequency feature that survives downscaling
intact.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Plate:
    """Plate circle in full-resolution pixel coordinates."""
    x: float
    y: float
    r: float

    def mm_per_px(self, plate_diameter_mm: float) -> float:
        return plate_diameter_mm / (2.0 * self.r)


def detect_plate(bgr, scale: int = 4, min_radius_frac: float = 0.22,
                 max_radius_frac: float = 0.42, param2: int = 80) -> Plate:
    """Hough-detect the plate circle.

    The radius bounds are fractions of the image WIDTH, not pixels, so the same
    values work across cameras and resolutions as long as the plate fills a
    broadly similar share of the frame. Widen them for an unusual rig rather
    than rescaling the image.

    `param2` is the Hough accumulator threshold and is the one parameter that
    depends on absolute resolution: it counts edge votes, so a small image casts
    fewer of them. The default suits photographs around 1500-4000 px wide. Lower
    it if detection fails on a smaller image.
    """
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 9)
    sh, sw = gray.shape
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=sw // 4,
        param1=100, param2=param2,
        minRadius=int(min_radius_frac * sw), maxRadius=int(max_radius_frac * sw))
    if circles is None:
        raise RuntimeError(
            f"no plate circle found in a {w}x{h} image. Lower param2 (currently "
            f"{param2}; it counts edge votes, so small images need less), widen "
            "min_radius_frac/max_radius_frac, or pass the circle explicitly via the "
            "manifest's x, y, r columns.")
    c = circles[0]
    best = c[int(np.argmin(np.hypot(c[:, 0] - sw / 2, c[:, 1] - sh / 2)))]
    return Plate(*(float(v) * scale for v in best))


def overlay_plate(bgr, plate: Plate, inner: float):
    """Diagnostic: the detected edge in red, the analysed inner disc in green."""
    vis = bgr.copy()
    cv2.circle(vis, (int(plate.x), int(plate.y)), int(plate.r), (0, 0, 255), 12)
    cv2.circle(vis, (int(plate.x), int(plate.y)), int(inner * plate.r), (0, 255, 0), 8)
    return cv2.resize(vis, (1000, int(1000 * bgr.shape[0] / bgr.shape[1])))
