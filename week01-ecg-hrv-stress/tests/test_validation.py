import numpy as np

from hrv.ecg import detect_r_peaks, synthetic_ecg
from hrv.validation import beat_scores, match_beats

REF = np.arange(1.0, 20.0, 0.8)


def test_perfect_match():
    s = beat_scores(REF, REF + 0.01)
    assert s["sensitivity"] == 1.0 and s["precision"] == 1.0


def test_missed_and_extra_are_counted():
    detected = np.sort(np.append(np.delete(REF, 5), 3.3))
    s = beat_scores(REF, detected)
    assert (s["missed"], s["extra"], s["tp"]) == (1, 1, len(REF) - 1)
    _, missed, extra = match_beats(REF, detected)
    np.testing.assert_allclose(missed, [REF[5]])
    np.testing.assert_allclose(extra, [3.3])


def test_beyond_tolerance_is_not_a_match():
    s = beat_scores(REF, REF + 0.3, tolerance=0.15)
    assert s["tp"] == 0 and s["missed"] == len(REF) and s["extra"] == len(REF)


def test_one_detection_cannot_match_two_beats():
    s = beat_scores([1.0, 1.1], [1.05])
    assert s["tp"] == 1 and s["missed"] == 1 and s["extra"] == 0


def test_empty_inputs():
    s = beat_scores(REF, [])
    assert s["tp"] == 0 and s["missed"] == len(REF)


def test_detector_scores_on_synthetic_ecg():
    _, x, truth = synthetic_ecg(duration=60, fs=250)
    s = beat_scores(truth, detect_r_peaks(x, 250) / 250)
    assert s["sensitivity"] > 0.99 and s["precision"] > 0.99
