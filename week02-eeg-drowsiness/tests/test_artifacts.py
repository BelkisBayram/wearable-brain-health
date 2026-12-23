import numpy as np
import pytest

from eeg.artifacts import (artifact_mask, clean_window_flags, detect_blinks, detect_muscle,
                           robust_sigma)
from eeg.synthetic import add_blinks, add_muscle, synthetic_eeg

FS = 250


def test_add_blinks_peak_is_at_the_requested_time_and_height():
    x = add_blinks(np.zeros(10 * FS), FS, [4.0], amplitude=100.0)
    assert x.argmax() / FS == pytest.approx(4.0, abs=0.01)
    assert x.max() == pytest.approx(100.0)
    assert x[: 3 * FS].max() == 0 and x[5 * FS:].max() == 0


def test_add_blinks_near_the_edge_does_not_crash():
    assert add_blinks(np.zeros(FS), FS, [0.0, 1.0]).max() > 0


def test_robust_sigma_matches_std_for_gaussian_and_ignores_outliers():
    x = np.random.default_rng(0).standard_normal(100000)
    assert robust_sigma(x) == pytest.approx(1.0, abs=0.02)
    x[:50] = 1000.0
    assert robust_sigma(x) == pytest.approx(1.0, abs=0.03)


def test_detects_every_blink_at_the_right_time():
    _, x = synthetic_eeg(duration=60, fs=FS, alpha_rms=9.0, seed=3)
    times = [5, 12, 20.5, 31, 44, 52]
    found = detect_blinks(add_blinks(x, FS, times), FS)
    assert len(found) == len(times)
    assert np.allclose(found, times, atol=0.15)


@pytest.mark.parametrize("seed", range(5))
def test_no_blinks_reported_in_clean_eeg(seed):
    _, x = synthetic_eeg(duration=60, fs=FS, alpha_rms=9.0, seed=seed)
    assert len(detect_blinks(x, FS)) == 0


def test_blinks_closer_than_min_gap_count_once():
    _, x = synthetic_eeg(duration=30, fs=FS, seed=1)
    x = add_blinks(x, FS, [10.0, 10.4])
    assert len(detect_blinks(x, FS, min_gap=1.0)) == 1


def test_detects_muscle_burst_windows_only():
    _, x = synthetic_eeg(duration=60, fs=FS, alpha_rms=9.0, seed=4)
    starts, flags = detect_muscle(add_muscle(x, FS, [(20, 3), (45, 2)], rms=15.0), FS)
    assert set(starts[flags]) <= {20, 21, 22, 45, 46}
    assert flags[21] and flags[45]


@pytest.mark.parametrize("seed", range(5))
def test_no_muscle_flagged_in_clean_eeg(seed):
    _, x = synthetic_eeg(duration=60, fs=FS, alpha_rms=9.0, seed=seed)
    assert not detect_muscle(x, FS)[1].any()


def test_mask_and_window_flags_by_hand():
    mask = artifact_mask(20 * FS, FS, blink_times=[5.0], muscle_starts=[10, 11],
                         muscle_flags=[False, True], blink_margin=0.4)
    assert mask[int(5 * FS)] and not mask[int(4.5 * FS)]
    assert not mask[int(10.5 * FS)] and mask[int(11.5 * FS)]
    starts = np.arange(0, 13)           # 8 s windows every 1 s on a 20 s signal
    ok = clean_window_flags(starts, 8.0, FS, mask)
    # blink at 5 s touches windows starting 0..5; muscle at 11-12 s touches windows 4..11
    assert list(np.flatnonzero(ok)) == [12]


def test_bad_arguments_raise():
    x = np.zeros(10 * FS)
    with pytest.raises(ValueError):
        detect_blinks(x, FS, k=0)
    with pytest.raises(ValueError):
        detect_muscle(x, FS, window_s=0)
