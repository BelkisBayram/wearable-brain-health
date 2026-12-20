from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stroke.splits import TEST, random_slice_folds, seen_scan_share, threshold_scans
from tests.test_day05 import toy_table

BASE = Path(__file__).resolve().parents[1]


def test_random_slice_folds_are_balanced_but_break_scans():
    t = toy_table()
    fold = random_slice_folds(t.label)
    assert sorted(np.unique(fold)) == [0, 1, 2, 3, 4]
    shares = pd.crosstab(fold, t.label, normalize="columns")
    assert np.allclose(shares, 0.2, atol=0.03)
    assert seen_scan_share(t.scan, fold) > 0.9
    assert (random_slice_folds(t.label) == fold).all()


def test_seen_scan_share_is_zero_for_scan_level_folds():
    t = toy_table()
    assert seen_scan_share(t.scan, t.fold) == 0
    assert seen_scan_share([1, 1, 2, 2], [0, 1, 0, 0]) == 0.5


def test_threshold_slices_by_image_ignore_scans():
    t = toy_table().assign(image=lambda d: np.arange(len(d)))
    train = (t.fold != 0).to_numpy()
    held = threshold_scans(t, train, by="image")
    assert not held[~train].any()
    assert set(t.scan[held]) & set(t.scan[train & ~held])  # the same scans on both sides


@pytest.mark.skipif(not (BASE / "results/day06_predictions.csv").exists(), reason="Day 6 not run")
def test_day06_every_development_slice_is_scored_once_and_never_by_its_own_training():
    p = pd.read_csv(BASE / "results/day06_predictions.csv")
    split = pd.read_csv(BASE / "splits/split_v2.csv").set_index("image")
    assert not (split.loc[p.image].fold == TEST).any()
    assert (split.loc[p.image].fold.to_numpy() == p.fold.to_numpy()).all()
    scored = p[p.role == "scored"]
    assert scored.image.is_unique and len(scored) == (split.fold != TEST).sum()
    assert (scored.random_fold == scored.model_without_fold).all()
    held = p[p.role == "threshold"]
    assert (held.random_fold != held.model_without_fold).all()
    for k, part in held.groupby("model_without_fold"):
        assert not set(part.image) & set(scored.image[scored.random_fold == k])
