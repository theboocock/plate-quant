"""What makes a colony "positive", per assay.

An assay is deliberately thin: it names the per-colony statistic that carries
the signal and the direction that counts as positive. Everything else --
finding colonies, referencing them to the agar, calibrating a threshold -- is
shared, which is what makes two assays comparable and what stops a new one
from quietly changing how colonies are counted.

To add an assay:
  1. make sure measure.py emits the per-colony statistic it needs (for a
     fluorescence readout that means a new column, probably from a separate
     channel or a second exposure of the same plate);
  2. add an Assay entry here;
  3. nothing else.
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Assay:
    name: str
    statistic: str      # column in the colony table
    positive: str       # "greater" or "less" than the threshold
    label: str          # what a positive colony is called, for reports
    description: str

    def call(self, values, threshold):
        return values > threshold if self.positive == "greater" else values < threshold


ASSAYS: Dict[str, Assay] = {
    "red_white": Assay(
        name="red_white",
        statistic="da",
        positive="greater",
        label="red",
        description=(
            "ADE2 red/white pigment. da = a*_colony - a*_agar, so a colony redder "
            "than its own plate's agar scores high. Referencing to the agar is what "
            "makes plates with different white balance comparable."),
    ),
    # GFP is NOT implemented. The seam is here, and the honest reason it is empty
    # is that the right statistic depends on how the plate is imaged: a green
    # channel under blue excitation, a ratio against a brightfield exposure of the
    # same plate, or a dedicated fluorescence image. Guessing one would produce a
    # number that looks fine and means nothing. measure.py already emits db (the
    # blue-yellow axis) and dL, so a first pass may need no new measurement at all.
}


def get(name: str) -> Assay:
    if name not in ASSAYS:
        raise SystemExit(
            f"unknown assay {name!r}. Available: {sorted(ASSAYS)}. "
            "See assays.py for how to add one.")
    return ASSAYS[name]
