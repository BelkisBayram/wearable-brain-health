from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stroke.hu import pad_square, to_small, to_windows
from stroke.lesion import colour_mask, head_mask, keep_inside_head, measure, midline, small_mask
from stroke.splits import TEST

BASE = Path(__file__).resolve().parents[1]
SIZE = 256


def fake_head(tilt=0.0, lesion_hu=None):
    """An ellipse with skull (1000 HU) and brain (35 HU), plus an optional round lesion."""
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    a = np.deg2rad(tilt)
    u, v = np.cos(a) * (x - 128) + np.sin(a) * (y - 120), -np.sin(a) * (x - 128) + np.cos(a) * (y - 120)
    r = np.hypot(u / 70, v / 95)
    hu = np.full((SIZE, SIZE), -1000.0, np.float32)
    hu[r < 1] = 1000
    hu[r < 0.9] = 35
    lesion = np.hypot(u - 30, v) < 12
    if lesion_hu is not None:
        hu[lesion] = lesion_hu
    return hu, lesion


def test_pad_square_centres_the_image():
    out = pad_square(np.ones((4, 8), np.float32), -200)
    assert out.shape == (8, 8) and out[2:6].min() == 1 and out[:2].max() == -200


def test_to_small_clips_air_and_metal():
    hu = np.full((512, 600), -1000, np.float32)
    hu[200:260, 200:260] = 20000
    out = to_small(hu)
    assert out.shape == (SIZE, SIZE)
    assert (out.min(), out.max()) == pytest.approx((-200, 300), abs=0.01)


def test_windows_put_their_level_in_the_middle():
    out = to_windows(np.array([[0.0, 40.0, 80.0]]))
    assert out.shape == (3, 1, 3)
    assert out[0, 0].tolist() == [0, 0.5, 1]


def test_colour_mask_fills_outlines_and_ignores_grey():
    png = np.full((60, 60, 3), 120, np.uint8)
    png[10:30, 10:30] = (0, 0, 255)
    png[12:28, 12:28] = 120
    assert colour_mask(png).sum() == 400


def test_marks_outside_the_head_are_dropped():
    hu, lesion = fake_head()
    cube = np.zeros_like(lesion)
    cube[225:245, 225:245] = True
    assert (keep_inside_head(lesion | cube, head_mask(hu)) == lesion).all()


@pytest.mark.parametrize("tilt", [0, 17, -25])
def test_contrast_to_the_opposite_side(tilt):
    hu, lesion = fake_head(tilt, lesion_hu=60)
    assert midline(hu)[1] > 0.97
    out = measure(hu, lesion, mm=0.9)
    assert out["minus_mirror_hu"] == pytest.approx(25, abs=1)
    assert out["minus_ring_hu"] == pytest.approx(25, abs=1)
    assert out["mirror_overlap"] < 0.05


def test_small_mask_keeps_the_lesion_share():
    mask = np.zeros((512, 512), bool)
    mask[100:200, 100:200] = True
    assert small_mask(mask).mean() == pytest.approx(mask.mean(), rel=0.02)


def test_committed_table_has_no_locked_slices():
    split = pd.read_csv(BASE / "splits/split_v2.csv")
    table = pd.read_csv(BASE / "results/day02_lesions.csv")
    wanted = split[(split.fold != TEST) & (split.stroke == 1)]
    assert set(table.image) == set(wanted.image)
    assert (table.area_cm2 > 0).all()
