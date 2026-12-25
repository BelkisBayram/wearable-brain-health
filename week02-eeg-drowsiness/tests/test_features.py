import numpy as np
import pytest

from eeg.features import FEATURES, feature_series, smooth, window_features
from eeg.synthetic import synthetic_eeg, synthetic_state_eeg

FS = 250


def tone(freq, amp, seconds=8.0):
    t = np.arange(int(seconds * FS)) / FS
    return amp * np.sin(2 * np.pi * freq * t)


def test_pure_theta_sine_is_all_theta():
    f = window_features(tone(6.0, 5.0), FS)
    assert f["rel_theta"] > 0.97
    assert f["rel_alpha"] < 0.02


def test_theta_alpha_ratio_matches_known_power_ratio():
    # Power of a sine is A^2/2, so amplitudes 2 and 1 give a power ratio of 4.
    f = window_features(tone(6.0, 2.0) + tone(10.0, 1.0), FS)
    assert f["theta_alpha"] == pytest.approx(4.0, rel=0.05)


def test_slow_fast_ratio_matches_known_power_ratio():
    # theta amp 2 (power 2), alpha amp 2 (power 2), beta amp 1 (power 0.5): (2 + 2) / 0.5 = 8
    x = tone(6.0, 2.0) + tone(10.0, 2.0) + tone(20.0, 1.0)
    assert window_features(x, FS)["slow_fast"] == pytest.approx(8.0, rel=0.05)


def test_features_do_not_change_when_signal_is_scaled():
    _, x = synthetic_eeg(duration=8, fs=FS, seed=3)
    a, b = window_features(x, FS), window_features(0.3 * x, FS)
    for name in FEATURES:
        assert b[name] == pytest.approx(a[name], rel=1e-9)


def test_relative_powers_add_to_one():
    _, x = synthetic_eeg(duration=8, fs=FS, seed=4)
    f = window_features(x, FS)
    assert sum(f[n] for n in FEATURES if n.startswith("rel_")) == pytest.approx(1.0)


def test_ratio_is_nan_when_denominator_has_no_power():
    # A real spectrum never has exactly zero power in a band, so replace it with a made-up one.
    import eeg.features as ft
    original = ft.relative_band_powers
    ft.relative_band_powers = lambda w, fs: {"delta": 0.5, "theta": 0.5, "alpha": 0.0, "beta": 0.0}
    try:
        f = ft.window_features(np.zeros(8 * FS), FS)
    finally:
        ft.relative_band_powers = original
    assert np.isnan(f["theta_alpha"]) and np.isnan(f["slow_fast"])


def test_feature_series_shape_and_times():
    _, x = synthetic_eeg(duration=30, fs=FS, seed=1)
    times, table = feature_series(x, FS, window_s=8.0, step_s=1.0)
    assert table.shape == (23, len(FEATURES))
    assert times[0] == 4.0 and times[-1] == 26.0
    assert not np.isnan(table).any()


def test_feature_series_marks_rejected_windows_nan():
    _, x = synthetic_eeg(duration=12, fs=FS, seed=1)
    keep = np.array([True, False, True, True, True])
    _, table = feature_series(x, FS, keep=keep)
    assert np.isnan(table[1]).all()
    assert not np.isnan(table[[0, 2, 3, 4]]).any()


def test_feature_series_wrong_keep_length_raises():
    _, x = synthetic_eeg(duration=12, fs=FS)
    with pytest.raises(ValueError):
        feature_series(x, FS, keep=[True, True])


def test_smooth_constant_stays_constant():
    assert np.allclose(smooth(np.full(10, 2.5), 4), 2.5)


def test_smooth_is_causal_and_averages_last_n():
    out = smooth(np.array([0.0, 0.0, 0.0, 6.0, 6.0, 6.0]), 3)
    assert out.tolist() == [0.0, 0.0, 0.0, 2.0, 4.0, 6.0]


def test_smooth_does_not_use_the_future():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = a.copy(); b[3] = 100.0
    assert np.allclose(smooth(a, 3)[:3], smooth(b, 3)[:3])


def test_smooth_skips_nan_and_keeps_all_nan_as_nan():
    out = smooth(np.array([2.0, np.nan, 4.0, np.nan, np.nan]), 2)
    assert out[0] == 2.0 and out[1] == 2.0 and out[2] == 4.0 and out[3] == 4.0
    assert np.isnan(out[4])


def test_smooth_works_column_by_column():
    table = np.column_stack([np.arange(5.0), np.full(5, 7.0)])
    out = smooth(table, 2)
    assert out.shape == (5, 2) and np.allclose(out[:, 1], 7.0)
    assert out[4, 0] == pytest.approx(3.5)


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_smooth_bad_n_raises(bad):
    with pytest.raises(ValueError):
        smooth(np.ones(4), bad)


def test_state_eeg_follows_requested_sizes():
    _, x = synthetic_state_eeg(60, FS, theta=[(0, 0.0), (60, 0.0)], alpha=[(0, 0.0), (60, 0.0)],
                               beta=[(0, 0.0), (60, 0.0)], background_rms=1.0)
    _, y = synthetic_state_eeg(60, FS, theta=[(0, 0.0), (60, 0.0)], alpha=[(0, 0.0), (60, 0.0)],
                               beta=[(0, 0.0), (60, 0.0)], background_rms=0.0)
    assert np.std(x) == pytest.approx(1.0, rel=0.05) and np.allclose(y, 0.0)


def test_state_eeg_theta_grows_over_time():
    _, x = synthetic_state_eeg(120, FS, theta=[(0, 1.0), (120, 10.0)], alpha=[(0, 3.0), (120, 3.0)],
                               beta=[(0, 3.0), (120, 3.0)], seed=2)
    times, table = feature_series(x, FS)
    col = FEATURES.index("theta_alpha")
    assert table[times < 30, col].mean() < 0.5 * table[times > 90, col].mean()


def test_state_eeg_same_seed_same_signal():
    kw = dict(theta=[(0, 2.0), (10, 4.0)], alpha=[(0, 3.0), (10, 3.0)], beta=[(0, 3.0), (10, 3.0)])
    assert np.array_equal(synthetic_state_eeg(10, FS, seed=5, **kw)[1],
                          synthetic_state_eeg(10, FS, seed=5, **kw)[1])
