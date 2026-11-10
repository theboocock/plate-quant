"""Command line: `platequant count` and `platequant classify`.

count     segment every plate and report colony counts. This is the whole tool
          for a survival experiment: no colour, no threshold, no control plate
          needed.

classify  everything count does, plus an assay call per colony. Needs a
          statistic (see assays.py) and a threshold (see calibrate.py).

Both write a per-colony table, so a run done as `count` can be re-analysed as
`classify` later without re-segmenting -- and a `classify` run always contains
the counts, so nobody has to choose up front.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2lab

from . import __version__
from .assays import ASSAYS, get as get_assay
from .calibrate import classify as apply_threshold, sensitivity, thresholds
from .detect import detect_plate, overlay_plate
from .manifest import plate_override, read_manifest
from .measure import measure
from .segment import SegmentParams, Segmentation, overlay_colonies, segment


def quantify(m: pd.DataFrame, params: SegmentParams, qc_dir: str | None,
             plate_diameter_mm: float, verbose: bool = True) -> pd.DataFrame:
    """Segment and measure every plate in the manifest."""
    if qc_dir:
        os.makedirs(qc_dir, exist_ok=True)
    out = []
    for row in m.to_dict("records"):
        bgr = cv2.imread(row["path"])
        if bgr is None:
            raise SystemExit(f"could not read image: {row['path']}")
        plate = plate_override(row) or detect_plate(bgr)
        seg = segment(bgr, plate, params)
        lab = rgb2lab(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        df = measure(lab, seg, row["stem"], params)

        for key in ("group", "condition", "control", "dilution", "volume_ul"):
            df[key] = row[key]
        # Carried per plate, not just printed: these bound how much the count could
        # be wrong. A shape rejection is typically a fused pair of touching colonies,
        # so n + 2*shape_rejected is the worst-case recount, and the gap between that
        # and n is the counting uncertainty a crowded plate carries.
        df["n_rejected_area"] = df.attrs["rejected"]["area"]
        df["n_rejected_shape"] = df.attrs["rejected"]["shape"]
        df["plate_r_px"] = plate.r
        df["mm_per_px"] = plate.mm_per_px(plate_diameter_mm)
        df["area_mm2"] = df["area"] * df["mm_per_px"] ** 2
        out.append(df)

        if qc_dir:
            cv2.imwrite(os.path.join(qc_dir, row["stem"] + "_plate.jpg"),
                        overlay_plate(bgr, plate, params.inner))
            vis = overlay_colonies(bgr, seg)
            cv2.imwrite(os.path.join(qc_dir, row["stem"] + "_seg.jpg"),
                        cv2.resize(vis, (1200, int(1200 * vis.shape[0] / vis.shape[1]))))
            cy, cx = int(plate.y), int(plate.x)
            cv2.imwrite(os.path.join(qc_dir, row["stem"] + "_seg_crop.jpg"),
                        vis[max(0, cy - 400):cy + 400, max(0, cx - 400):cx + 400])
        if verbose:
            rej = df.attrs["rejected"]
            print(f"  {row['stem']:<16s} n={len(df):5d}  colony={df['area_mm2'].median():.3f}mm2"
                  f"  (rejected {rej['area']} area, {rej['shape']} shape)")
    return pd.concat(out, ignore_index=True)


def _counts(colonies: pd.DataFrame, reference: str | None) -> pd.DataFrame:
    t = (colonies.groupby(["group", "condition", "image"], sort=True)
         .agg(colonies=("colony", "size"),
              area_mm2_median=("area_mm2", "median"),
              rejected_area=("n_rejected_area", "first"),
              rejected_shape=("n_rejected_shape", "first"),
              dilution=("dilution", "first"), volume_ul=("volume_ul", "first"))
         .reset_index())
    # worst case: every shape rejection was really two touching colonies
    t["colonies_max"] = t["colonies"] + 2 * t["rejected_shape"]
    have = t["dilution"].notna() & t["volume_ul"].notna()
    t["cfu_per_ml"] = np.where(
        have, t["colonies"] * t["dilution"] / (t["volume_ul"] / 1000.0), np.nan)

    if reference is not None:
        if reference not in set(t["condition"]):
            raise SystemExit(f"--reference {reference!r} is not a condition in the "
                             f"manifest. Conditions: {sorted(set(t['condition']))}")
        # Ratio on CFU where both plates carry dilution/volume, else on raw counts;
        # a raw-count ratio between differently diluted plates would be meaningless,
        # so that case is refused rather than silently reported.
        base = t[t["condition"] == reference].set_index("group")
        num = "cfu_per_ml" if t["cfu_per_ml"].notna().all() else "colonies"
        if num == "colonies":
            d = t.groupby("group")["dilution"].nunique(dropna=False)
            v = t.groupby("group")["volume_ul"].nunique(dropna=False)
            bad = sorted(set(d[d > 1].index) | set(v[v > 1].index))
            if bad:
                raise SystemExit(
                    f"groups {bad} mix dilutions or volumes but do not give both for "
                    "every plate, so a ratio cannot be formed. Fill in dilution and "
                    "volume_ul for all plates in those groups.")
        t[f"ratio_vs_{reference}"] = [
            r[num] / base.loc[r["group"], num] if r["group"] in base.index else np.nan
            for _, r in t.iterrows()]
    return t


def _summary(d: pd.DataFrame, assay, thr: pd.DataFrame) -> pd.DataFrame:
    t = (d.groupby(["group", "condition", "image"], sort=True)
         .agg(total=("is_positive", "size"), positive=("is_positive", "sum"),
              stat_median=(assay.statistic, "median"))
         .reset_index())
    t["negative"] = t["total"] - t["positive"]
    t["pct_positive"] = (100 * t["positive"] / t["total"]).round(2)
    t = t.merge(thr, on="group", how="left")
    return t.rename(columns={"positive": f"n_{assay.label}",
                             "pct_positive": f"pct_{assay.label}"})


def _common(ap):
    ap.add_argument("--manifest", required=True, help="CSV describing the plates")
    ap.add_argument("--images", default=".", help="directory holding the images")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--plate-diameter-mm", type=float, default=90.0)
    ap.add_argument("--no-qc", action="store_true",
                    help="skip the segmentation overlay images")
    ap.add_argument("--segment-classes", type=int, default=SegmentParams.classes,
                    choices=(2, 3),
                    help="lightness populations the foreground threshold assumes. "
                         "2 (default) is agar vs colony. Use 3 where pigment makes "
                         "a third population and the single cut would score the "
                         "pigmented colonies as agar -- see segment.py")
    ap.add_argument("--inner", type=float, default=SegmentParams.inner,
                    help="fraction of the plate radius analysed (edge colonies "
                         "are distorted and are excluded by default)")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="platequant",
        description="Count and classify colonies on plate photographs.")
    ap.add_argument("--version", action="version", version=f"platequant {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("count", help="colony counts only (survival); no colour, "
                                     "no control plate needed")
    _common(c)
    c.add_argument("--reference", help="condition to express other conditions as a "
                                       "ratio of, within each group (e.g. glucose)")

    k = sub.add_parser("classify", help="counts plus a per-colony assay call")
    _common(k)
    k.add_argument("--assay", default="red_white", choices=sorted(ASSAYS))
    k.add_argument("--calibration", default="auto",
                   choices=["auto", "control", "otsu"],
                   help="auto uses the control plate when the group has one and "
                        "falls back to otsu when it does not")
    k.add_argument("--k", type=float, default=3.0,
                   help="control threshold = control mean + k SD")
    k.add_argument("--threshold", type=float,
                   help="explicit cut, overriding calibration entirely")
    k.add_argument("--reference", help="condition to express counts as a ratio of")

    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    params = SegmentParams(inner=a.inner, classes=a.segment_classes)
    m = read_manifest(a.manifest, a.images)

    print(f"platequant {__version__}: {len(m)} plates, "
          f"{m['group'].nunique()} group(s)", file=sys.stderr)
    colonies = quantify(m, params, None if a.no_qc else os.path.join(a.out, "qc"),
                        a.plate_diameter_mm)

    counts = _counts(colonies, getattr(a, "reference", None))

    if a.cmd == "count":
        colonies.to_csv(os.path.join(a.out, "colonies.csv"), index=False)
        counts.to_csv(os.path.join(a.out, "counts.csv"), index=False)
        print("\n=== colony counts ===")
        print(counts.to_string(index=False))
        print(f"\nwrote {a.out}/colonies.csv, {a.out}/counts.csv")
        return 0

    assay = get_assay(a.assay)
    thr = thresholds(colonies, assay, mode=a.calibration, k=a.k, fixed=a.threshold)
    d = apply_threshold(colonies, assay, thr)
    summ = _summary(d, assay, thr)

    d.to_csv(os.path.join(a.out, "colonies.csv"), index=False)
    counts.to_csv(os.path.join(a.out, "counts.csv"), index=False)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    print(f"\n=== {assay.name}: {assay.description.splitlines()[0]} ===")
    print(summ.to_string(index=False))

    if (thr["calibration"] == "otsu").any():
        groups = thr.loc[thr["calibration"] == "otsu", "group"].tolist()
        print(f"\nWARNING: group(s) {groups} had no control plate, so the threshold is "
              f"\n  an Otsu split of their own values. On a plate that is really all one "
              f"\n  class this reports something near 50% and cannot tell you so. Treat "
              f"\n  these rates as provisional.", file=sys.stderr)

    if (thr["calibration"] == "control").any():
        sens = sensitivity(colonies[colonies["group"].isin(
            thr.loc[thr["calibration"] == "control", "group"])], assay)
        sens.to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
        print("\n=== positive rate vs threshold choice (control-calibrated groups) ===")
        print(sens.pivot_table(index=["group", "condition"], columns="k",
                               values="pct_positive").to_string())

    print(f"\nwrote {a.out}/{{colonies,counts,summary}}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
