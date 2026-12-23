"""Find eye blinks and muscle bursts in one EEG channel, and skip the windows they touch."""
import numpy as np
from scipy.signal import find_peaks

from eeg.filtering import bandpass, notch


def robust_sigma(x):
    """Spread estimate that large rare events (blinks) barely change: 1.4826 * MAD."""
    x = np.asarray(x, dtype=float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def detect_blinks(x, fs, k=6.0, min_gap=1.0):
    """Return blink peak times in s.

    Blinks are big, slow, positive bumps (forehead electrode assumed). Keep 0.5-8 Hz, then
    take peaks higher than k robust standard deviations. Peaks closer than min_gap s count once.
    """
    if k <= 0 or min_gap <= 0:
        raise ValueError("k and min_gap must be positive")
    slow = bandpass(x, fs, 0.5, 8.0, order=2)
    peaks, _ = find_peaks(slow, height=k * robust_sigma(slow), distance=int(min_gap * fs))
    return peaks / fs


def detect_muscle(x, fs, window_s=1.0, k=6.0, mains=50.0):
    """Flag windows with too much 30-100 Hz activity (muscle).

    Returns (window start times in s, boolean flag per window). The 50 Hz hum is notched out
    first. A window is flagged when its high-frequency RMS exceeds the median over the recording
    by k robust standard deviations. This assumes muscle is present in under half of the windows.
    """
    if window_s <= 0 or k <= 0:
        raise ValueError("window_s and k must be positive")
    fast = bandpass(notch(x, fs, mains), fs, 30.0, 100.0, order=4)
    size = int(round(window_s * fs))
    n = fast.size // size
    rms = np.sqrt(np.mean(fast[:n * size].reshape(n, size) ** 2, axis=1))
    flags = rms > np.median(rms) + k * robust_sigma(rms)
    return np.arange(n) * window_s, flags


def artifact_mask(n, fs, blink_times=(), muscle_starts=(), muscle_flags=(), window_s=1.0,
                  blink_margin=0.4):
    """Boolean per sample: True where a blink (+/- blink_margin s) or flagged muscle window sits."""
    mask = np.zeros(n, dtype=bool)
    m = int(round(blink_margin * fs))
    for t in blink_times:
        c = int(round(t * fs))
        mask[max(c - m, 0):c + m + 1] = True
    for s, flagged in zip(muscle_starts, muscle_flags):
        if flagged:
            mask[int(round(s * fs)):int(round((s + window_s) * fs))] = True
    return mask


def clean_window_flags(starts, window_s, fs, mask):
    """True for each sliding window (from sliding_windows) that has no artifact sample in it."""
    return np.array([not mask[int(round(s * fs)):int(round((s + window_s) * fs))].any()
                     for s in starts], dtype=bool)
