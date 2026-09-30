"""Where the positive/negative threshold comes from.

Two modes, and which one was used is recorded for every plate, because they do
not carry the same weight:

  control   A plate in the same group is declared negative (editor off, no
            reporter, whatever the assay's null is). The threshold is that
            plate's mean + k SD. This is the defensible mode: the cut is set by
            an empirical null measured on the same agar, same day, same white
            balance, and the resulting positive rate on the control plate is
            itself a readout of how well it worked.

  otsu      No negative plate exists, so the threshold is the bimodal split of
            the experimental plate's own values. This assumes the plate really
            does contain both classes in appreciable numbers. On a plate that
            is all one class Otsu will still return a cut and will split noise
            down the middle, reporting something near 50%. That failure is
            silent by nature, so `calibration` travels with every row and the
            summary refuses to hide it.

The threshold is computed PER GROUP, never globally: white balance, agar batch
and exposure all shift the scale, and a global cut would not treat two groups
equally.
"""
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

from .assays import Assay


def _control_threshold(values: np.ndarray, k: float) -> float:
    if values.size < 20:
        raise SystemExit(
            f"control plate has only {values.size} colonies; too few to set a "
            "threshold from. Use --calibration otsu, or pass --threshold.")
    return float(np.mean(values) + k * np.std(values, ddof=1))


def thresholds(colonies: pd.DataFrame, assay: Assay, mode: str = "auto",
               k: float = 3.0, fixed: float | None = None) -> pd.DataFrame:
    """One threshold per group. Returns group, threshold, calibration, n_control."""
    stat = assay.statistic
    out = []
    for group, g in colonies.groupby("group", sort=True):
        ctl = g[g["control"]]
        if fixed is not None:
            out.append((group, float(fixed), "fixed", len(ctl)))
        elif mode == "otsu" or (mode == "auto" and ctl.empty):
            if mode == "auto" and ctl.empty:
                pass  # recorded as otsu below; the summary flags it
            out.append((group, float(threshold_otsu(g[stat].to_numpy())), "otsu", 0))
        else:
            if ctl.empty:
                raise SystemExit(
                    f"group {group!r} has no control plate but --calibration control "
                    "was requested. Mark one with control=yes in the manifest, or use "
                    "--calibration otsu.")
            out.append((group, _control_threshold(ctl[stat].to_numpy(), k),
                        "control", len(ctl)))
    return pd.DataFrame(out, columns=["group", "threshold", "calibration", "n_control"])


def classify(colonies: pd.DataFrame, assay: Assay, thr: pd.DataFrame) -> pd.DataFrame:
    d = colonies.merge(thr, on="group", how="left", validate="many_to_one")
    d["is_positive"] = assay.call(d[assay.statistic], d["threshold"])
    return d


def sensitivity(colonies: pd.DataFrame, assay: Assay, ks=(2.0, 3.0, 4.0, 5.0)) -> pd.DataFrame:
    """Positive rate as the control cut moves, per plate.

    A fold-change between two plates can be very sensitive to k when one of them
    sits near the threshold, so this table belongs beside any headline fold and
    not in an appendix.
    """
    stat = assay.statistic
    rows = []
    for k in ks:
        thr = thresholds(colonies, assay, mode="control", k=k)
        d = classify(colonies, assay, thr)
        for (img, grp, cond), g in d.groupby(["image", "group", "condition"], sort=True):
            rows.append(dict(k=k, image=img, group=grp, condition=cond,
                             pct_positive=round(100 * g["is_positive"].mean(), 2)))
    return pd.DataFrame(rows)
