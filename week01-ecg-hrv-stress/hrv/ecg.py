"""Synthetic ECG generation and R-peak detection."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def synthetic_ecg(duration=60.0, fs=250, mean_hr=70.0, hrv_std=0.04, noise=0.05, seed=0):
    """Return (time, signal, true_r_times). Each beat is a sum of Gaussian waves."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * fs)) / fs
    beats, now = [], 0.5
    while now < duration - 0.5:
        beats.append(round(now * fs) / fs)
        now += max(0.35, rng.normal(60.0 / mean_hr, hrv_std))
    # (amplitude, offset from R in s, width in s) for P, Q, R, S, T
    waves = [(0.12, -0.18, 0.025), (-0.10, -0.035, 0.010), (1.0, 0.0, 0.011),
             (-0.22, 0.035, 0.010), (0.28, 0.25, 0.045)]
    x = np.zeros_like(t)
    for beat in beats:
        for amp, offset, width in waves:
            x += amp * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    x += 0.15 * np.sin(2 * np.pi * 0.25 * t)  # baseline wander
    x += rng.normal(0.0, noise, t.size)
    return t, x, np.array(beats)


def detect_r_peaks(signal, fs):
    """Band-pass, differentiate, square, integrate, then refine on the filtered ECG."""
    b, a = butter(2, [5, 18], btype="bandpass", fs=fs)
    filtered = filtfilt(b, a, signal)
    energy = np.gradient(filtered) ** 2
    window = int(0.12 * fs)
    energy = np.convolve(energy, np.ones(window) / window, mode="same")
    candidates, _ = find_peaks(energy, height=0.3 * np.percentile(energy, 98),
                               distance=int(0.3 * fs))
    half = int(0.08 * fs)
    peaks = []
    for c in candidates:
        start = max(0, c - half)
        peaks.append(start + int(np.argmax(filtered[start:c + half + 1])))
    return np.unique(peaks)
