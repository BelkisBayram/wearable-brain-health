import numpy as np
import pytest

from ppg.peaks import detect_pulse_peaks, heart_rate, match_beats
from ppg.synthetic import synthetic_ppg


@pytest.mark.parametrize("hr", [45, 70, 100, 140, 180])
def test_finds_every_beat_on_clean_signal(hr):
    _, x, truth = synthetic_ppg(60, 64, hr, noise=0.05, seed=1)
    found = detect_pulse_peaks(x, 64)
    keep = lambda t: t[(t > 3) & (t < 57)]
    s = match_beats(keep(truth), keep(found))
    assert s["missed"] == 0 and s["extra"] <= 1


@pytest.mark.parametrize("hr", [60, 100, 180])
def test_heart_rate_error_is_small(hr):
    _, x, truth = synthetic_ppg(60, 64, hr, noise=0.05, seed=2)
    found = detect_pulse_peaks(x, 64)
    found = found[(found > 3) & (found < 57)]
    assert abs(heart_rate(found)[1] - hr) < 1.0


def test_peak_times_are_more_precise_than_one_sample():
    # With 32 Hz sampling one sample is 31 ms; interpolation should do better than half of that.
    _, x, truth = synthetic_ppg(60, 32, 70, hrv=0.0, noise=0.01, wander=0.0, seed=3)
    found = detect_pulse_peaks(x, 32)
    inside = truth[(truth > 3) & (truth < 57)]
    err = [np.min(np.abs(found - t)) for t in inside]
    assert np.mean(err) < 0.008


def test_baseline_movement_does_not_create_peaks():
    _, x, truth = synthetic_ppg(60, 64, 70, noise=0.02, wander=3.0, seed=4)  # wander 3x the pulse
    found = detect_pulse_peaks(x, 64)
    s = match_beats(truth[(truth > 3) & (truth < 57)], found[(found > 3) & (found < 57)])
    assert s["missed"] == 0 and s["extra"] == 0


def test_signal_scale_and_offset_do_not_matter():
    _, x, _ = synthetic_ppg(30, 64, 80, seed=5)
    np.testing.assert_allclose(detect_pulse_peaks(x, 64), detect_pulse_peaks(500 * x + 2000, 64))


def test_flat_signal_gives_no_peaks():
    assert len(detect_pulse_peaks(np.ones(640), 64)) == 0


def test_too_fast_peaks_are_ignored():
    # two beats 0.2 s apart (300 bpm) are one peak when max_bpm is 200
    t = np.arange(0, 10, 1 / 64)
    x = sum(np.exp(-0.5 * ((t - c) / 0.05) ** 2) for c in (2.0, 2.2, 5.0, 8.0))
    assert len(detect_pulse_peaks(x, 64)) == 3


def test_heart_rate_median_ignores_one_missed_beat():
    times = np.arange(0, 30, 0.8)  # 75 bpm
    inst, med = heart_rate(np.delete(times, 10))
    assert med == pytest.approx(75.0)
    assert inst.min() == pytest.approx(37.5)  # the gap shows up as one half-rate value


def test_heart_rate_needs_two_peaks():
    inst, med = heart_rate([1.0])
    assert len(inst) == 0 and np.isnan(med)


def test_match_beats_counts():
    s = match_beats([1.0, 2.0, 3.0], [1.02, 2.5, 3.01, 3.02])
    assert s == {"hit": 2, "missed": 1, "extra": 2}


def test_match_beats_uses_each_peak_once():
    assert match_beats([1.0, 1.05], [1.02])["hit"] == 1


def test_bad_arguments():
    x = np.zeros(640)
    with pytest.raises(ValueError):
        detect_pulse_peaks(x, 10)           # fs too low for the 8 Hz cut-off
    with pytest.raises(ValueError):
        detect_pulse_peaks(x[:100], 64)     # too short
    with pytest.raises(ValueError):
        detect_pulse_peaks(x, 64, max_bpm=0)
