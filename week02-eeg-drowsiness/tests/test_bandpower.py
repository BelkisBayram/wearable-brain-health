import numpy as np
import pytest

from eeg.bandpower import band_powers, relative_band_powers
from eeg.synthetic import synthetic_eeg

FS = 250


def sine(freq, amplitude, duration=60.0):
    t = np.arange(int(duration * FS)) / FS
    return amplitude * np.sin(2 * np.pi * freq * t)


@pytest.mark.parametrize("band, freq", [("delta", 2), ("theta", 6),
                                        ("alpha", 10), ("beta", 20)])
def test_sine_power_lands_in_its_band(band, freq):
    power = band_powers(sine(freq, 10.0), FS)
    assert power[band] == pytest.approx(10.0 ** 2 / 2, rel=0.01)
    assert sum(power.values()) - power[band] < 0.01


def test_two_sines_are_separated():
    power = band_powers(sine(6, 4.0) + sine(10, 10.0), FS)
    assert power["theta"] == pytest.approx(8.0, rel=0.01)
    assert power["alpha"] == pytest.approx(50.0, rel=0.01)


def test_gain_changes_absolute_but_not_relative_power():
    _, x = synthetic_eeg(fs=FS)
    assert band_powers(2 * x, FS)["alpha"] == pytest.approx(4 * band_powers(x, FS)["alpha"])
    assert relative_band_powers(2 * x, FS) == pytest.approx(relative_band_powers(x, FS))


def test_relative_powers_sum_to_one():
    _, x = synthetic_eeg(fs=FS)
    assert sum(relative_band_powers(x, FS).values()) == pytest.approx(1.0)


def test_more_alpha_gives_more_relative_alpha():
    for seed in range(5):
        _, low = synthetic_eeg(fs=FS, alpha_rms=3.0, seed=seed)
        _, high = synthetic_eeg(fs=FS, alpha_rms=9.0, seed=seed)
        assert relative_band_powers(high, FS)["alpha"] > relative_band_powers(low, FS)["alpha"]


def test_synthetic_eeg_is_reproducible_and_sized():
    t, a = synthetic_eeg(duration=10, fs=FS, seed=3)
    _, b = synthetic_eeg(duration=10, fs=FS, seed=3)
    assert t.size == a.size == 10 * FS
    assert np.array_equal(a, b)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        band_powers(np.zeros(FS), FS)  # shorter than one window
    with pytest.raises(ValueError):
        relative_band_powers(np.zeros(10 * FS), FS)
