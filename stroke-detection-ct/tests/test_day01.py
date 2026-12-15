from pathlib import Path

import numpy as np
import pandas as pd

from stroke.scans import GE, SIEMENS, TOSHIBA, merge_twins, scan_groups, scan_key, similarity
from stroke.splits import TEST, assign_folds

SPLIT = Path(__file__).resolve().parents[1] / "splits/split_v2.csv"


def groups_of(uids):
    keys, times = zip(*(scan_key(u, "[0.45, 0.45]", "") for u in uids))
    return scan_groups(keys, times)


def test_ge_slices_share_a_scan():
    g = groups_of([GE + "2.278.3.111.222.1.7", GE + "2.278.3.111.222.1.8", GE + "2.278.3.111.999.1.8"])
    assert g[0] == g[1] != g[2]


def test_toshiba_scans_are_split_by_time():
    g = groups_of([TOSHIBA + f"2.5.1.37.55.{t}.123456" for t in (1550000000, 1550000003, 1550009000)])
    assert g[0] == g[1] != g[2]


def test_siemens_session_stamp():
    g = groups_of([SIEMENS + f"5.1.4.7777.{s}" for s in ("1" * 20 + "000000001", "1" * 20 + "000000002",
                                                         "2" * 20 + "000000001")])
    assert g[0] == g[1] != g[2]


def test_identical_images_merge_groups():
    a, b = np.random.default_rng(0).integers(0, 255, (2, 48, 48))
    g = merge_twins(np.array([0, 1, 2]), similarity([a, a, b]))
    assert g[0] == g[1] != g[2]


def test_groups_never_cross_folds():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(200), 4)
    labels = np.repeat(rng.integers(0, 3, 200), 4)
    fold = assign_folds(labels, groups)
    assert set(fold) == {TEST, 0, 1, 2, 3, 4}
    assert pd.Series(fold).groupby(groups).nunique().max() == 1


def test_committed_split_keeps_scans_together_and_is_balanced():
    split = pd.read_csv(SPLIT)
    assert split.image.is_unique
    assert split.groupby("scan").fold.nunique().max() == 1
    rates = split.groupby("fold").stroke.mean()
    assert (rates - split.stroke.mean()).abs().max() < 0.03
