"""Describe each colony.

Colour is summarised as the median CIE-Lab inside an ERODED colony footprint,
which avoids both the halo at the colony edge and the specular highlight on
top. Segmentation runs on 8-bit lightness, but colour is measured in true
float Lab: the 8-bit Lab quantisation is too coarse for the small a*
differences that separate a pale pink colony from a white one.

Everything is expressed RELATIVE TO THAT PLATE'S OWN AGAR (da = a*_colony -
a*_agar, and likewise db, dL). Photographs differ in white balance and rarely
carry a colour standard, so only agar-referenced values are comparable between
plates. This is the single most important convention in the package: an
absolute a* cut that works on one rig is meaningless on another, whereas da is
portable.

Adding a new assay (e.g. GFP) means adding a COLUMN here -- a per-colony
statistic in whatever channel that assay reads -- and an entry in assays.py.
It does not mean touching segmentation.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops

from .segment import SegmentParams, Segmentation


def measure(bgr_lab: np.ndarray, seg: Segmentation, image: str,
            p: SegmentParams = SegmentParams()) -> pd.DataFrame:
    """One row per accepted colony.

    `bgr_lab` is the float Lab image (skimage.color.rgb2lab output).
    """
    L, A, B = bgr_lab[:, :, 0], bgr_lab[:, :, 1], bgr_lab[:, :, 2]

    # Agar reference: plate interior, well away from any colony. The dilation
    # keeps the colony halo out of the reference.
    agar_px = seg.plate_mask & ~ndi.binary_dilation(
        seg.foreground, np.ones((9, 9)), iterations=3)
    if agar_px.sum() < 100:
        raise RuntimeError(f"{image}: almost no clear agar left to reference against; "
                           "the plate is probably overgrown (lawn rather than colonies).")
    lref = float(np.median(L[agar_px]))
    agar_px &= ~(agar_px & (L < lref - 8))        # drop marker strokes on the lid
    agar = {k: float(np.median(v[agar_px])) for k, v in (("L", L), ("a", A), ("b", B))}

    diam = seg.colony_diam_px
    min_area = np.pi * (p.min_frac * diam / 2) ** 2
    max_area = np.pi * (p.max_frac * diam / 2) ** 2

    rows, rejected = [], {"area": 0, "shape": 0}
    for prop in regionprops(seg.labels):
        area = int(prop.area)
        if not (min_area <= area <= max_area):
            rejected["area"] += 1
            continue
        if prop.eccentricity > p.ecc_max or prop.solidity < p.sol_min:
            rejected["shape"] += 1
            continue

        sl = prop.slice
        sub = seg.labels[sl] == prop.label
        core = ndi.binary_erosion(sub, np.ones((3, 3)), iterations=2)
        if core.sum() < 20:
            core = sub
        cy, cx = ndi.center_of_mass(sub)
        av = A[sl][core]

        # Sectoring: split the core at its median a*, then measure how far apart
        # the two halves sit in SPACE, normalised by colony radius. A uniform
        # colony (red or white) scores ~0; a half-and-half sectored colony, the
        # signature of an edit acquired after the first division, scores large.
        pyx = np.argwhere(core)
        hi = av > np.median(av)
        if hi.sum() >= 5 and (~hi).sum() >= 5:
            sep = float(np.linalg.norm(pyx[hi].mean(0) - pyx[~hi].mean(0)))
            sector_sep = sep / np.sqrt(area / np.pi)
            sector_amp = float(np.median(av[hi]) - np.median(av[~hi]))
        else:
            sector_sep = sector_amp = np.nan

        rows.append(dict(
            image=image, colony=int(prop.label), area=area, colony_diam_px=diam,
            x=float(cx + sl[1].start), y=float(cy + sl[0].start),
            L=float(np.median(L[sl][core])), a=float(np.median(A[sl][core])),
            b=float(np.median(B[sl][core])),
            eccentricity=float(prop.eccentricity), solidity=float(prop.solidity),
            a_sd=float(np.std(av)),
            a_p10=float(np.percentile(av, 10)), a_p90=float(np.percentile(av, 90)),
            core_n=int(core.sum()),
            sector_sep=sector_sep, sector_amp=sector_amp,
            agar_L=agar["L"], agar_a=agar["a"], agar_b=agar["b"]))

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"{image}: no colonies survived the size/shape filters.")
    df["da"] = df["a"] - df["agar_a"]
    df["db"] = df["b"] - df["agar_b"]
    df["dL"] = df["L"] - df["agar_L"]
    df["a_spread"] = df["a_p90"] - df["a_p10"]
    df.attrs["rejected"] = rejected
    return df
