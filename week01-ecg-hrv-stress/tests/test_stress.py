import numpy as np
import pytest

from hrv.stress import (FEATURES, hrv_features, leave_one_person_out, per_person_accuracy,
                        simulate_beats, simulate_dataset)


@pytest.fixture(scope="module")
def data():
    return simulate_dataset(n_people=6, windows=2, seed=1)


def test_features_are_finite_and_ordered():
    beats = simulate_beats(np.random.default_rng(0), 72, 30, 30, 0.25, 180)
    values = dict(zip(FEATURES, hrv_features(beats)))
    assert np.all(np.isfinite(list(values.values())))
    assert values["mean_hr"] == pytest.approx(72, abs=1.5)


def test_dataset_is_balanced_and_reproducible(data):
    X, y, groups, baseline = data
    assert X.shape == (24, len(FEATURES)) and baseline.shape == X.shape
    assert y.sum() == 12
    assert np.array_equal(X, simulate_dataset(n_people=6, windows=2, seed=1)[0])


def test_baseline_is_per_person_and_not_a_sample(data):
    X, _, groups, baseline = data
    for g in np.unique(groups):
        assert np.all(baseline[groups == g] == baseline[groups == g][0])
        assert not np.any(np.all(X == baseline[groups == g][0], axis=1))


def test_held_out_person_is_never_used_for_training():
    """Each person has a private marker that predicts the label only for that person."""
    groups = np.repeat(np.arange(6), 4)
    y = np.tile([0, 0, 1, 1], 6)
    X = np.zeros((24, 6))
    X[np.arange(24), groups] = 2 * y - 1
    predicted = leave_one_person_out(X, y, groups)
    assert np.mean(predicted == y) == 0.5  # nothing learnable without the same person


def test_learns_a_clear_difference():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(5), 8)
    y = np.tile([0] * 4 + [1] * 4, 5)
    X = rng.normal(0, 0.1, (40, 3)) + y[:, None]
    predicted = leave_one_person_out(X, y, groups)
    assert np.all(per_person_accuracy(y, predicted, groups) == 1.0)
