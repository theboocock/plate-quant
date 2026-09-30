"""End-to-end tests on synthetic plates.

Synthetic rather than real images because the truth is then known exactly: we
place N colonies of which M are pigmented, so counting and classification can
be scored rather than eyeballed. The real plates this package was written for
are not redistributable, and a test that needs them is a test nobody else can
run.
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from platequant.assays import get as get_assay
from platequant.calibrate import classify, thresholds
from platequant.detect import detect_plate
from platequant.measure import measure
from platequant.segment import segment

AGAR = (140, 130, 105)     # BGR, a blue-grey agar
WHITE = (225, 220, 215)
RED = (165, 170, 220)      # BGR -> high R, i.e. pigmented
# Sized like a real plate photograph. Hough's accumulator threshold counts edge
# votes, so a toy-sized synthetic plate would fail detection for a reason that
# has nothing to do with the code under test.
R_PLATE = 560
SIZE = 1600


def make_plate(path, n=260, frac_red=0.0, seed=0, colony_r=12):
    """A plate with n colonies on a jittered grid, a known fraction pigmented."""
    rng = np.random.default_rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    cx = cy = SIZE // 2
    cv2.circle(img, (cx, cy), R_PLATE, AGAR, -1)

    spacing = 48
    spots = []
    for gy in range(-R_PLATE, R_PLATE, spacing):
        for gx in range(-R_PLATE, R_PLATE, spacing):
            jx, jy = rng.integers(-8, 9, 2)
            x, y = gx + jx, gy + jy
            if np.hypot(x, y) < 0.80 * R_PLATE:
                spots.append((cx + x, cy + y))
    rng.shuffle(spots)
    spots = spots[:n]
    n_red = int(round(frac_red * len(spots)))
    for i, (x, y) in enumerate(spots):
        cv2.circle(img, (int(x), int(y)), colony_r, RED if i < n_red else WHITE, -1)
    cv2.imwrite(path, img)
    return len(spots), n_red


def run(path):
    bgr = cv2.imread(path)
    plate = detect_plate(bgr)
    seg = segment(bgr, plate)
    from skimage.color import rgb2lab
    lab = rgb2lab(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    return measure(lab, seg, os.path.basename(path)), plate


def test_detect_finds_the_plate(tmp_path):
    p = str(tmp_path / "a.png")
    make_plate(p)
    plate = detect_plate(cv2.imread(p))
    assert abs(plate.x - SIZE / 2) < 20
    assert abs(plate.y - SIZE / 2) < 20
    assert abs(plate.r - R_PLATE) < 30


def test_counts_recover_truth(tmp_path):
    p = str(tmp_path / "a.png")
    n, _ = make_plate(p, n=240, seed=1)
    df, _ = run(p)
    # the inner-disc crop legitimately drops a few colonies near the rim
    assert 0.90 * n <= len(df) <= n


def test_pigment_separates(tmp_path):
    """Red colonies must score higher on the assay statistic than white ones."""
    p = str(tmp_path / "a.png")
    make_plate(p, n=240, frac_red=0.5, seed=2)
    df, _ = run(p)
    hi, lo = df["da"].quantile(0.75), df["da"].quantile(0.25)
    assert hi - lo > 2.0, "the two colour populations are not separated in da"


def test_control_calibration_scores_the_right_fraction(tmp_path):
    ctl, exp = str(tmp_path / "ctl.png"), str(tmp_path / "exp.png")
    make_plate(ctl, n=240, frac_red=0.0, seed=3)
    n, n_red = make_plate(exp, n=240, frac_red=0.40, seed=4)

    frames = []
    for path, is_ctl, cond in ((ctl, True, "control"), (exp, False, "test")):
        df, _ = run(path)
        df["group"], df["condition"], df["control"] = "g", cond, is_ctl
        frames.append(df)
    colonies = pd.concat(frames, ignore_index=True)

    assay = get_assay("red_white")
    thr = thresholds(colonies, assay, mode="control", k=3.0)
    assert thr.loc[0, "calibration"] == "control"
    d = classify(colonies, assay, thr)

    # the control plate defines the null, so it must score ~0% positive
    assert d[d["control"]]["is_positive"].mean() < 0.02
    got = d[~d["control"]]["is_positive"].mean()
    assert abs(got - n_red / n) < 0.06, f"expected ~{n_red/n:.2f} positive, got {got:.2f}"


def test_otsu_fallback_when_no_control(tmp_path):
    p = str(tmp_path / "a.png")
    n, n_red = make_plate(p, n=240, frac_red=0.40, seed=5)
    df, _ = run(p)
    df["group"], df["condition"], df["control"] = "g", "test", False
    assay = get_assay("red_white")
    thr = thresholds(df, assay, mode="auto")
    assert thr.loc[0, "calibration"] == "otsu"
    got = classify(df, assay, thr)["is_positive"].mean()
    assert abs(got - n_red / n) < 0.08


def test_cli_count_and_classify(tmp_path):
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    make_plate(str(img_dir / "ctl.png"), n=240, frac_red=0.0, seed=6)
    make_plate(str(img_dir / "exp.png"), n=240, frac_red=0.5, seed=7)
    man = tmp_path / "m.csv"
    man.write_text("image,group,condition,control\n"
                   "ctl.png,g,glucose,yes\n"
                   "exp.png,g,galactose,no\n")

    for cmd, extra in (("count", ["--reference", "glucose"]), ("classify", [])):
        out = tmp_path / cmd
        r = subprocess.run(
            [sys.executable, "-m", "platequant.cli", cmd, "--manifest", str(man),
             "--images", str(img_dir), "--out", str(out), "--no-qc"] + extra,
            capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert (out / "counts.csv").exists()
    summ = pd.read_csv(tmp_path / "classify" / "summary.csv")
    gal = summ[summ["condition"] == "galactose"].iloc[0]
    glu = summ[summ["condition"] == "glucose"].iloc[0]
    assert glu["pct_red"] < 2
    assert 40 < gal["pct_red"] < 60


def test_missing_manifest_column_is_a_clear_error(tmp_path):
    man = tmp_path / "m.csv"
    man.write_text("image,condition\na.png,glucose\n")
    from platequant.manifest import read_manifest
    with pytest.raises(SystemExit, match="group"):
        read_manifest(str(man), str(tmp_path))
