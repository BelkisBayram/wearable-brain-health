import numpy as np
import pytest

from hrv.ecg import detect_r_peaks, synthetic_ecg
from hrv.time_domain import rr_intervals, time_domain_hrv


def test_rr_intervals_are_in_ms():
    assert rr_intervals([1.0, 1.8, 2.65]) == pytest.approx([800.0, 850.0])


def test_hand_computed_values():
    # successive differences: +50, -100, +60 ms
    m = time_domain_hrv([800, 850, 750, 810])
    assert m["mean_hr"] == pytest.approx(60000 / 802.5)
    assert m["sdnn"] == pytest.approx(np.sqrt(5075 / 3))
    assert m["rmssd"] == pytest.approx(np.sqrt(16100 / 3))
    assert m["pnn50"] == pytest.approx(200 / 3)  # exactly 50 ms does not count


def test_exact_50ms_step_from_times_does_not_count():
    assert time_domain_hrv(rr_intervals([0.1, 0.9, 1.75]))["pnn50"] == 0.0


def test_constant_rhythm_has_no_variability():
    m = time_domain_hrv([1000] * 10)
    assert m["mean_hr"] == pytest.approx(60.0)
    assert m["sdnn"] == m["rmssd"] == m["pnn50"] == 0.0


def test_too_few_intervals_raises():
    with pytest.raises(ValueError):
        time_domain_hrv([800])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_metrics_from_detected_peaks_match_truth(seed):
    fs = 250
    _, x, truth = synthetic_ecg(duration=300, fs=fs, seed=seed)
    found = time_domain_hrv(rr_intervals(detect_r_peaks(x, fs) / fs))
    ref = time_domain_hrv(rr_intervals(truth))
    assert found["mean_hr"] == pytest.approx(ref["mean_hr"], abs=0.5)
    assert found["sdnn"] == pytest.approx(ref["sdnn"], abs=3.0)
    assert found["rmssd"] == pytest.approx(ref["rmssd"], abs=5.0)
