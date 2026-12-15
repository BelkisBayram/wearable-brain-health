from pathlib import Path

import numpy as np
import pandas as pd

from stroke.grouping import head_thumbnail, make_groups, thumbnail
from stroke.splits import TEST, assign_folds

SPLIT = Path(__file__).resolve().parents[1] / "splits/split_v1.csv"


def test_near_twins_share_a_group_and_others_do_not():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 255, (2, 48, 48)).astype(np.uint8)
    twin = np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8)
    g = make_groups([a, twin, b], [a, twin, b], [(512, 512)] * 3)
    assert g[0] == g[1] != g[2]


def test_unusual_size_links_slices():
    rng = np.random.default_rng(1)
    t = list(rng.integers(0, 255, (3, 48, 48)).astype(np.uint8))
    g = make_groups(t, t, [(574, 512), (574, 512), (512, 512)])
    assert g[0] == g[1] != g[2]


def test_thumbnail_size():
    assert thumbnail(np.zeros((512, 512), np.uint8)).shape == (48, 48)


def test_head_thumbnail_ignores_position():
    head = np.random.default_rng(3).integers(80, 255, (200, 160)).astype(np.uint8)
    a, b = np.zeros((2, 512, 512), np.uint8)
    a[50:250, 60:220] = head
    b[250:450, 300:460] = head
    assert np.array_equal(head_thumbnail(a), head_thumbnail(b))


def test_groups_never_cross_folds():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(200), 4)
    labels = np.repeat(rng.integers(0, 3, 200), 4)
    fold = assign_folds(labels, groups)
    assert set(fold) == {TEST, 0, 1, 2, 3, 4}
    assert pd.Series(fold).groupby(groups).nunique().max() == 1


def test_committed_split_keeps_groups_together_and_is_balanced():
    split = pd.read_csv(SPLIT)
    assert split.file.is_unique
    assert split.groupby("group").fold.nunique().max() == 1
    rates = split.groupby("fold").stroke.mean()
    assert (rates - split.stroke.mean()).abs().max() < 0.03
