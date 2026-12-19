from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stroke.evaluate import per_fold_scores, sensitivity_at_specificity_with_interval
from stroke.splits import TEST, threshold_scans

BASE = Path(__file__).resolve().parents[1]


def toy_table(n_scans=120, per_scan=4, seed=0):
    rng = np.random.default_rng(seed)
    label = np.repeat(rng.choice(["Normal", "Normal", "Ischemia", "Bleeding"], n_scans), per_scan)
    return pd.DataFrame({"label": label, "scan": np.repeat(range(n_scans), per_scan),
                         "fold": np.repeat(np.arange(n_scans) % 5, per_scan),
                         "probability": (label != "Normal") + rng.normal(0, 0.6, len(label))})


def test_threshold_scans_are_whole_training_groups():
    t = toy_table()
    train = (t.fold != 0).to_numpy()
    held = threshold_scans(t, train)
    assert not held[~train].any()
    assert not set(t.scan[held]) & set(t.scan[train & ~held])
    assert 0.07 < held.sum() / train.sum() < 0.2
    assert set(t.label[held]) == {"Normal", "Ischemia", "Bleeding"}


def test_per_fold_scores_use_the_given_threshold():
    t = toy_table()
    out = per_fold_scores(t, threshold=10.0)
    assert sorted(out) == [0, 1, 2, 3, 4]
    assert all(v["specificity"] == 1 and v["sensitivity_ischemia"] == 0 for v in out.values())


def test_exact_specificity_interval_contains_the_point_and_ranks_models():
    t = toy_table()
    good = sensitivity_at_specificity_with_interval(t, repeats=100)
    noisy = t.assign(probability=t.probability + np.random.default_rng(1).normal(0, 3, len(t)))
    weak = sensitivity_at_specificity_with_interval(noisy, repeats=100)
    for key, (point, low, high) in good.items():
        assert low <= point <= high
        assert point > weak[key][0]


@pytest.mark.skipif(not (BASE / "results/day05_predictions.csv").exists(), reason="Day 5 not run")
def test_day05_every_development_slice_is_scored_once_by_a_model_that_never_saw_its_scan():
    p = pd.read_csv(BASE / "results/day05_predictions.csv")
    split = pd.read_csv(BASE / "splits/split_v2.csv").set_index("image")
    assert not (split.loc[p.image].fold == TEST).any()
    scored = p[p.role == "scored"]
    assert scored.image.is_unique and len(scored) == (split.fold != TEST).sum()
    assert (scored.fold == scored.model_without_fold).all()
    threshold = p[p.role == "threshold"]
    assert (threshold.fold != threshold.model_without_fold).all()
    for k, part in threshold.groupby("model_without_fold"):
        assert not set(part.scan) & set(scored.scan[scored.fold == k])
