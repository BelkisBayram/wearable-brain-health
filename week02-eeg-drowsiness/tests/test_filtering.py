import numpy as np
import pytest

from eeg.bandpower import band_powers
from eeg.filtering import bandpass, clean, notch, sliding_windows
from eeg.synthetic import add_drift, add_mains, synthetic_eeg

FS = 250


def sine(freq, amplitude=10.0, duration=30.0):
    t = np.arange(int(duration * FS)) / FS
    return amplitude * np.sin(2 * np.pi * freq * t)


def middle_rms(x):
    """RMS ignoring the first and last 3 s, where filters have edge effects."""
    return np.sqrt(np.mean(x[3 * FS:-3 * FS] ** 2))


def gain(filtered, freq):
    return middle_rms(filtered) / middle_rms(sine(freq))


def test_bandpass_keeps_alpha():
    assert gain(bandpass(sine(10), FS), 10) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("freq", [0.1, 50, 80])
def test_bandpass_blocks_outside_frequencies(freq):
    assert gain(bandpass(sine(freq), FS), freq) < 0.1


def test_notch_removes_mains_and_spares_neighbours():
    assert gain(notch(sine(50), FS), 50) < 0.01
    for freq in (10, 30, 40):
        assert gain(notch(sine(freq), FS), freq) == pytest.approx(1.0, abs=0.03)


def test_clean_removes_drift_and_hum_from_eeg():
    _, x = synthetic_eeg(duration=60, fs=FS, alpha_rms=9.0)
    dirty = add_mains(add_drift(x, FS), FS)
    cleaned = clean(dirty, FS)
    # the cleaned trace is much closer to the true one than the dirty trace is
    err_dirty = np.sqrt(np.mean((dirty - x)[3 * FS:-3 * FS] ** 2))
    err_clean = np.sqrt(np.mean((cleaned - x)[3 * FS:-3 * FS] ** 2))
    assert err_clean < 0.25 * err_dirty


def test_drift_corrupts_delta_power_until_filtered():
    _, x = synthetic_eeg(duration=60, fs=FS)
    drifted = add_drift(x, FS)
    assert band_powers(drifted, FS)["delta"] > 5 * band_powers(x, FS)["delta"]
    assert band_powers(clean(drifted, FS), FS)["delta"] < 2 * band_powers(x, FS)["delta"]


def test_window_count_and_content():
    x = np.arange(20 * FS, dtype=float)
    starts, w = sliding_windows(x, FS, window_s=8, step_s=2)
    assert w.shape == (7, 8 * FS)               # starts at 0, 2, ..., 12 s
    assert list(starts) == [0, 2, 4, 6, 8, 10, 12]
    assert np.array_equal(w[3], x[6 * FS:14 * FS])


def test_window_exactly_one_and_too_short():
    assert sliding_windows(np.zeros(8 * FS), FS, 8, 1)[1].shape == (1, 8 * FS)
    starts, w = sliding_windows(np.zeros(5 * FS), FS, 8, 1)
    assert starts.size == 0 and w.shape[0] == 0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        bandpass(np.zeros(1000), FS, low=0.5, high=200)
    with pytest.raises(ValueError):
        sliding_windows(np.zeros(1000), FS, step_s=0)
