import numpy as np
import pytest

from hrv.ecg import detect_r_peaks, oscillating_beats, synthetic_ecg
from hrv.frequency_domain import band_power, frequency_domain_hrv, rr_spectrum


def test_band_power_of_flat_spectrum():
    freqs = np.arange(0, 0.5, 0.01) + 0.005
    psd = np.full(freqs.size, 100.0)
    assert band_power(freqs, psd, 0.0, 0.2) == pytest.approx(20.0)


@pytest.mark.parametrize("lf_ms,hf_ms", [(40, 20), (20, 40), (30, 30)])
def test_recovers_known_band_power(lf_ms, hf_ms):
    m = frequency_domain_hrv(oscillating_beats(lf_ms=lf_ms, hf_ms=hf_ms))
    assert m["lf"] == pytest.approx(lf_ms ** 2 / 2, rel=0.10)
    assert m["hf"] == pytest.approx(hf_ms ** 2 / 2, rel=0.10)


def test_slow_breathing_moves_power_into_lf():
    m = frequency_domain_hrv(oscillating_beats(lf_ms=0, hf_ms=30, hf_hz=0.1))
    assert m["lf"] > 20 * m["hf"]


def test_constant_rhythm_has_no_power():
    m = frequency_domain_hrv(np.arange(0.0, 300.0, 1.0))
    assert m["lf"] == pytest.approx(0.0, abs=1e-9)
    assert m["hf"] == pytest.approx(0.0, abs=1e-9)


def test_short_recording_raises():
    with pytest.raises(ValueError):
        rr_spectrum(np.arange(0.0, 60.0, 0.8))


def test_from_detected_peaks_matches_true_beats():
    fs = 250
    _, x, truth = synthetic_ecg(duration=300, fs=fs, beat_times=oscillating_beats())
    found = frequency_domain_hrv(detect_r_peaks(x, fs) / fs)
    ref = frequency_domain_hrv(truth)
    assert found["lf"] == pytest.approx(ref["lf"], rel=0.05)
    assert found["hf"] == pytest.approx(ref["hf"], rel=0.05)
