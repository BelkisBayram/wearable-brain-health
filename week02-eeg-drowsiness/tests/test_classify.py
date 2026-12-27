import numpy as np
import pytest

from eeg.classify import (balanced_accuracy, baseline_normalize, fit_logistic,
                          leave_one_person_out, log_features, person_windows,
                          predict_proba, random_window_cv)
from eeg.features import FEATURES
from eeg.synthetic import synthetic_state_eeg

FS = 250


def blobs(n=200, gap=4.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n, 3)), rng.normal(gap, 1, (n, 3))])
    return X, np.r_[np.zeros(n), np.ones(n)]


def test_logistic_separates_far_blobs():
    X, y = blobs(gap=6)
    assert balanced_accuracy(y, predict_proba(fit_logistic(X, y), X) > 0.5) > 0.99


def test_logistic_overlapping_blobs_near_theory():
    # means differ by 1 in each of 3 dims -> distance sqrt(3), best possible accuracy Phi(sqrt(3)/2) = 0.807
    X, y = blobs(n=3000, gap=1.0, seed=1)
    acc = balanced_accuracy(y, predict_proba(fit_logistic(X, y), X) > 0.5)
    assert 0.79 < acc < 0.83


def test_logistic_ignores_feature_scale():
    X, y = blobs(gap=2)
    a = predict_proba(fit_logistic(X, y), X)
    b = predict_proba(fit_logistic(X * [1, 1000, 0.001], y), X * [1, 1000, 0.001])
    assert np.allclose(a, b, atol=1e-3)


def test_logistic_rejects_bad_input():
    X, y = blobs()
    with pytest.raises(ValueError):
        fit_logistic(X, y[:-1])
    with pytest.raises(ValueError):
        fit_logistic(X, y + 1)
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_logistic(X, y)


def test_balanced_accuracy_ignores_class_size():
    y = np.r_[np.zeros(90), np.ones(10)]
    assert balanced_accuracy(y, np.zeros(100)) == 0.5  # "always alert" is only chance
    with pytest.raises(ValueError):
        balanced_accuracy(np.zeros(5), np.zeros(5))


def test_baseline_normalize_subtracts_own_median():
    F = np.array([[1.0, 5], [3, 7], [10, 20], [12, 22]])
    out = baseline_normalize(F, 2)
    assert np.allclose(out[:2].mean(axis=0), 0)
    assert np.allclose(out[2], [8, 14])
    with pytest.raises(ValueError):
        baseline_normalize(F, 0)


def test_baseline_normalize_removes_person_offset():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (50, 3))
    a = baseline_normalize(base, 20)
    b = baseline_normalize(base + [3, -2, 5], 20)
    assert np.allclose(a, b)


def test_log_features_picks_columns():
    table = np.ones((2, len(FEATURES))) * np.e
    assert np.allclose(log_features(table), 1.0) and log_features(table).shape == (2, 3)


def make_person(seed, theta_gain=3.0, alpha=3.0):
    _, x = synthetic_state_eeg(
        300, FS, theta=[(0, 2), (200, 2), (200.01, 2 * theta_gain), (300, 2 * theta_gain)],
        alpha=[(0, alpha), (300, alpha)], beta=[(0, 4), (300, 4)], seed=seed)
    F, y, base = person_windows(x, FS, drowsy_from=200, n_baseline_s=100)
    return {"F": F, "y": y, "base": base}


def test_person_windows_labels_and_baseline():
    p = make_person(0)
    n = len(p["y"])
    assert n == 293  # 300 s, 8 s windows, 1 s step
    assert p["y"][0] == 0 and p["y"][-1] == 1
    assert np.isnan(p["y"]).sum() == 7  # windows that straddle 200 s
    assert p["base"].sum() == 93  # windows ending by 100 s


def test_loo_good_when_people_differ_little():
    people = [make_person(s) for s in range(4)]
    assert leave_one_person_out(people).min() > 0.95


def test_random_cv_runs_and_is_high_on_easy_data():
    people = [make_person(s) for s in range(4)]
    assert random_window_cv(people).min() > 0.95


def test_loo_does_not_score_baseline_windows():
    # a person whose whole calibration is the only alert part would have no alert windows to score
    p = make_person(0)
    p2 = dict(p)
    p2["base"] = np.ones_like(p["base"])
    with pytest.raises(ValueError):
        leave_one_person_out([p, p2])
