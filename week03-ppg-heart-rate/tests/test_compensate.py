import numpy as np
import pytest

from ppg.compensate import compensated_hr, remove_motion
from ppg.motion import add_motion_artifact, synthetic_accel
from ppg.spectrum import windowed_hr
from ppg.synthetic import synthetic_ppg

FS = 64


def _case(hr=100, strength=2.0, cad=2.0, seed=1, noise=0.05):
    t, clean, truth = synthetic_ppg(60, FS, hr, noise=noise, seed=seed)
    acc, lines = synthetic_accel(60, FS, cad, seed=seed + 1000)
    return clean, acc, add_motion_artifact(clean, acc, strength, seed=seed + 2000)


def test_artifact_is_removed_exactly_when_it_is_a_linear_mix():
    clean, acc, x = _case(strength=2.0)
    r, share = remove_motion(x, acc)
    assert np.std(r - (clean - clean.mean())) < 0.15 * clean.std()
    assert share > 0.7


def test_no_motion_means_little_is_removed():
    clean, acc, x = _case(strength=0)
    _, share = remove_motion(x, acc)
    assert share < 0.05  # only chance correlation with 3 random-ish axes


def test_output_has_zero_mean_and_same_length():
    _, acc, x = _case()
    r, _ = remove_motion(x, acc)
    assert len(r) == len(x) and abs(r.mean()) < 1e-9


def test_motion_hr_error_small_where_plain_spectrum_fails():
    clean, acc, x = _case(hr=100, strength=2.0)
    _, plain, _ = windowed_hr(x, FS)
    _, comp, _ = compensated_hr(x, acc, FS)
    assert np.median(np.abs(plain - 100)) > 20
    assert np.median(np.abs(comp - 100)) < 2


def test_delayed_artifact_needs_lags():
    clean, acc, _ = _case(strength=0)
    delayed = np.roll(acc, 5, axis=1)
    x = add_motion_artifact(clean, delayed, 2.0, seed=7)
    _, share0 = remove_motion(x, acc, lags=(0,))
    _, share5 = remove_motion(x, acc, lags=(0, 5))
    assert share5 > share0


def test_bad_arguments_raise():
    _, acc, x = _case()
    with pytest.raises(ValueError):
        remove_motion(x, acc[:, :-1])
    with pytest.raises(ValueError):
        remove_motion(x[:100], acc[:, :100], lags=(50,))
    with pytest.raises(ValueError):
        compensated_hr(x, acc[:, :-1], FS)
