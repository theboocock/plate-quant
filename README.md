# plate-quant

Count and classify colonies on plate photographs.

Two things, and they are separable on purpose:

- **`count`** — how many colonies are on each plate. This is the whole tool for a
  survival or plating-efficiency experiment. No colour, no threshold, no control
  plate needed.
- **`classify`** — everything `count` does, plus a per-colony call for an assay.
  Ships with ADE1 red/white pigment.

Segmentation is deliberately **colour-blind**: colonies are found by lightness and
only then described by colour. An assay can therefore never bias which colonies
exist, which is what keeps a red/white comparison from being circular.

## Install

```bash
conda env create -f environment.yml
conda activate platequant
pip install -e .
```

Or, into an existing environment: `pip install -e .` (add `[heic]` for iPhone
HEIC input, `[test]` to run the tests).

## Quick start

Write a manifest describing the plates:

```csv
image,group,condition,control
496_GLU.png,WT,glucose,yes
496_GAL.png,WT,galactose,no
UNG1_GLU.png,ung1d,glucose,yes
UNG1_GAL.png,ung1d,galactose,no
```

Then:

```bash
# survival only
platequant count    --manifest plates.csv --images ./img --out ./results \
                    --reference glucose

# survival plus the pigment call
platequant classify --manifest plates.csv --images ./img --out ./results \
                    --assay red_white --reference glucose
```

Outputs (CSV, in `--out`):

| file | contents |
|---|---|
| `colonies.csv` | one row per colony: position, area, colour, assay call |
| `counts.csv` | per plate: colonies, median area, CFU/mL, ratio vs `--reference` |
| `summary.csv` | per plate: positives, percent, threshold, calibration mode |
| `sensitivity.csv` | positive rate as the threshold moves (control-calibrated groups) |
| `qc/` | segmentation overlays, one per plate — **look at these** |

## The manifest

| column | required | meaning |
|---|---|---|
| `image` | yes | filename, relative to `--images` |
| `group` | yes | the unit a threshold is calibrated within, and a ratio taken within. Usually strain or genotype. |
| `condition` | yes | the arm within the group, e.g. galactose / glucose |
| `control` | no | `yes` marks the assay-negative plate of that group |
| `dilution`, `volume_ul` | no | fold dilution and volume plated; needed for CFU/mL and for any ratio between plates diluted differently |
| `x`, `y`, `r` | no | plate circle in pixels, to override detection where it fails |

Any other column is carried through to the outputs untouched.

## Where the threshold comes from

Per group, never globally — white balance, agar batch and exposure all shift the
scale, and a global cut would not treat two groups equally.

- **`control`** — a plate in the group is marked `control=yes`, and the threshold
  is that plate's mean + `k`·SD (default `k=3`). This is the defensible mode: the
  cut is set by an empirical null on the same agar, same day, same white balance,
  and the positive rate on the control plate is itself a readout of whether it
  worked.
- **`otsu`** — no control plate exists, so the cut is the bimodal split of the
  plate's own values. **This assumes the plate genuinely contains both classes.**
  On a plate that is really all one class, Otsu still returns a cut, splits noise
  down the middle and reports something near 50%. It cannot tell you it has done
  this, so the mode is recorded per plate and the run prints a warning.

`--calibration auto` (the default) uses the control where a group has one and
falls back to Otsu where it does not.

Colour is always measured **relative to that plate's own agar** (`da = a*_colony −
a*_agar`). Photographs differ in white balance and rarely carry a colour standard,
so an absolute cut that works on one rig is meaningless on another, whereas `da`
is portable. This is the single most important convention in the package.

## Read the sensitivity table

A fold-change between two plates can be very sensitive to `k` when one of them
sits near the threshold. On the ADE1 data this package was built for:

```
k                  2.0    3.0    4.0    5.0
WT    galactose  95.19  88.64  75.00  55.48
ung1d galactose  48.57  17.08   2.76   0.20
```

Same data, and the WT/ung1Δ ratio runs from 2.0× to 277× depending on the cut.
The direction is solid, a single fold number is not. Quote the percentages and
the distribution shift, and show this table beside any fold you report.

## Adding an assay (e.g. GFP)

The seam is `assays.py`. An assay names the per-colony statistic carrying the
signal and the direction that counts as positive; everything else is shared.

1. Make sure `measure.py` emits the statistic. For a fluorescence readout that
   likely means a new column from a separate channel or a second exposure of the
   same plate. `db` (blue–yellow) and `dL` are already emitted, so a first pass
   may need no new measurement at all.
2. Add an `Assay` entry.
3. Nothing else — segmentation, calibration, CLI and outputs all follow.

GFP is **not** implemented, and the empty slot is honest rather than lazy: the
right statistic depends on how the plate is imaged (green channel under blue
excitation? a ratio against brightfield? a dedicated fluorescence image?).
Guessing one would produce a number that looks fine and means nothing.

## Limits

- **One plate per condition is pseudoreplication.** Every P value you compute
  from a single plate is within-plate. This tool counts colonies; it cannot give
  you biological replicates you did not plate.
- **Pigment and biomass are entangled.** Pigment needs cells, so redness and
  colony size correlate. Do not read growth off a pigment plate.
- **Colonies near the rim are excluded** (`--inner`, default 0.87 of the radius)
  because plate curvature distorts them.
- **Overgrown plates fail loudly.** If colonies merge into a lawn there is no
  clear agar to reference against, and the run stops rather than guessing.

## Tests

```bash
pytest
```

Synthetic plates with a known number of colonies and a known pigmented fraction,
so counting and classification are scored rather than eyeballed.
