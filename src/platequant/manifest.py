"""The manifest: which image is which plate.

A CSV the user writes, because filenames are not a contract. Columns:

  image       REQUIRED  filename, relative to --images
  group       REQUIRED  the unit a threshold is calibrated within, and the unit
                        a survival ratio is taken within. Usually strain or
                        genotype. One group per comparison you want to be
                        internally controlled.
  condition   REQUIRED  the arm within the group (e.g. galactose / glucose).
  control     optional  yes/no. Marks the assay-negative plate of that group.
                        Absent or all-no means the run falls back to Otsu, and
                        says so.
  dilution    optional  fold dilution plated. Needed for CFU, and for any
                        survival ratio between plates diluted differently.
  volume_ul   optional  volume plated, microlitres. Same.
  x, y, r     optional  plate circle in pixels, to override detection on an
                        image where it fails.

Anything else in the file is carried through to the outputs untouched, so notes
columns are fine.
"""
import os

import pandas as pd

REQUIRED = ["image", "group", "condition"]
_TRUE = {"yes", "y", "true", "t", "1"}


def read_manifest(path: str, images_dir: str) -> pd.DataFrame:
    m = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in m.columns]
    if missing:
        raise SystemExit(f"{path}: manifest is missing required column(s): {missing}. "
                         f"Required: {REQUIRED}.")

    if "control" in m.columns:
        m["control"] = (m["control"].astype(str).str.strip().str.lower().isin(_TRUE))
    else:
        m["control"] = False

    for col in ("dilution", "volume_ul", "x", "y", "r"):
        if col not in m.columns:
            m[col] = pd.NA

    m["path"] = [os.path.join(images_dir, f) for f in m["image"]]
    absent = [p for p in m["path"] if not os.path.exists(p)]
    if absent:
        raise SystemExit("image(s) listed in the manifest were not found:\n  "
                         + "\n  ".join(absent))

    dup = m["image"][m["image"].duplicated()].tolist()
    if dup:
        raise SystemExit(f"{path}: image listed more than once: {dup}")

    # A plate is identified downstream by its image name, so it has to be the key.
    m["stem"] = [os.path.splitext(os.path.basename(f))[0] for f in m["image"]]
    return m


def plate_override(row):
    """The manual circle for this row, or None to detect it."""
    if pd.isna(row.get("x")) or pd.isna(row.get("y")) or pd.isna(row.get("r")):
        return None
    from .detect import Plate
    return Plate(float(row["x"]), float(row["y"]), float(row["r"]))
