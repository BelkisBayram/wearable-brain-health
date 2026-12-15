import numpy as np
import pytest

from hrv.ecg import detect_r_peaks
from hrv.physionet import load_record
from hrv.validation import beat_scores


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    try:
        return load_record(tmp_path_factory.mktemp("mitdb"))
    except Exception as error:  # offline: skip rather than fail
        pytest.skip(f"public recording not available: {error}")


def test_record_has_expected_shape(record):
    signal, fs, beats, symbols = record
    assert fs == 360
    assert signal.size == 650000
    assert beats.size == symbols.size > 2000
    assert np.all(np.diff(beats) > 0)


def test_detector_finds_nearly_all_beats_in_first_five_minutes(record):
    signal, fs, beats, _ = record
    n = 300 * fs
    scores = beat_scores(beats[beats < 300], detect_r_peaks(signal[:n], fs) / fs)
    assert scores["sensitivity"] > 0.99 and scores["precision"] > 0.99
