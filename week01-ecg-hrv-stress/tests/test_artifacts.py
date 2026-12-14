import numpy as np
import pytest

from hrv.artifacts import correct_beats, local_median
from hrv.ecg import oscillating_beats

REGULAR = np.arange(0.0, 60.0, 0.8)


def kinds(repairs):
    return [kind for _, kind in repairs]


def test_clean_rhythm_is_untouched():
    beats = oscillating_beats()
    fixed, repairs = correct_beats(beats)
    assert repairs == []
    np.testing.assert_array_equal(fixed, beats)


def test_local_median_ignores_one_outlier():
    rr = [800.0] * 5 + [1600.0] + [800.0] * 5
    np.testing.assert_array_equal(local_median(rr), 800.0)


@pytest.mark.parametrize("missing", [1, 2])
def test_missed_beats_are_inserted(missing):
    broken = np.delete(REGULAR, range(20, 20 + missing))
    fixed, repairs = correct_beats(broken)
    np.testing.assert_allclose(fixed, REGULAR)
    assert kinds(repairs) == ["missed"] * missing


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_extra_beat_is_removed(fraction):
    broken = np.sort(np.append(REGULAR, REGULAR[20] + fraction * 0.8))
    fixed, repairs = correct_beats(broken)
    np.testing.assert_allclose(fixed, REGULAR)
    assert kinds(repairs) == ["extra"]


def test_ectopic_beat_is_moved_back():
    broken = REGULAR.copy()
    broken[20] -= 0.25  # early beat followed by a compensatory pause
    fixed, repairs = correct_beats(broken)
    np.testing.assert_allclose(fixed, REGULAR)
    assert kinds(repairs) == ["ectopic"]


def test_unexplained_interval_is_reported_not_changed():
    broken = REGULAR.copy()
    broken[20:] += 0.4  # one interval of 1.5 times normal
    fixed, repairs = correct_beats(broken)
    np.testing.assert_array_equal(fixed, broken)
    assert kinds(repairs) == ["unresolved"]


def test_very_short_input():
    fixed, repairs = correct_beats([1.0, 1.8])
    assert repairs == [] and fixed.size == 2
