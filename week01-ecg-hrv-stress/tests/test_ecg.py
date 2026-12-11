import numpy as np
import pytest

from hrv.ecg import detect_r_peaks, synthetic_ecg


@pytest.mark.parametrize("hr,noise,seed", [(55, 0.02, 1), (70, 0.05, 2), (110, 0.08, 3)])
def test_detects_every_beat(hr, noise, seed):
    fs = 250
    _, x, truth = synthetic_ecg(fs=fs, mean_hr=hr, noise=noise, seed=seed)
    detected = detect_r_peaks(x, fs) / fs
    assert detected.size == truth.size
    assert np.max(np.abs(detected - truth)) < 0.03
