import numpy as np
import pytest

from ppg.synthetic import synthetic_ppg


def test_length_and_truth_inside_recording():
    t, x, beats = synthetic_ppg(30, 64, 70)
    assert len(t) == len(x) == 30 * 64
    assert beats.min() >= 0 and beats.max() < 30


def test_beat_count_matches_heart_rate():
    _, _, beats = synthetic_ppg(60, 64, 90, hrv=0.0)
    assert abs(len(beats) - 90) <= 1


def test_without_noise_the_maximum_is_at_a_true_beat():
    t, x, beats = synthetic_ppg(20, 256, 70, hrv=0.0, noise=0.0, wander=0.0)
    inside = beats[(beats > 1) & (beats < 19)]
    for b in inside:
        window = (t > b - 0.1) & (t < b + 0.1)
        assert abs(t[window][np.argmax(x[window])] - b) < 0.01


def test_peak_height_is_about_one_and_dicrotic_wave_is_smaller():
    t, x, beats = synthetic_ppg(20, 256, 60, hrv=0.0, noise=0.0, wander=0.0)
    b = beats[5]
    assert x[np.argmin(np.abs(t - b))] == pytest.approx(1.0, abs=0.02)
    assert x[np.argmin(np.abs(t - (b + 0.38)))] == pytest.approx(0.35, abs=0.05)


def test_same_seed_same_signal_different_seed_different_signal():
    a, b, c = synthetic_ppg(10, seed=1)[1], synthetic_ppg(10, seed=1)[1], synthetic_ppg(10, seed=2)[1]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_heart_rate_can_change_over_time():
    _, _, beats = synthetic_ppg(60, 64, lambda t: 60 if t < 30 else 120, hrv=0.0)
    assert abs((beats < 30).sum() - 30) <= 1
    assert abs((beats >= 30).sum() - 60) <= 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        synthetic_ppg(0)
    with pytest.raises(ValueError):
        synthetic_ppg(10, hr_bpm=300)
