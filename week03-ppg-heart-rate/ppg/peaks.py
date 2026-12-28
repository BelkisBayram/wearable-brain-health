"""Find pulse peaks in a PPG signal and turn them into heart rate."""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def detect_pulse_peaks(x, fs, low=0.5, high=8.0, max_bpm=200.0, rel_prominence=0.3):
    """Return peak times in s.

    1. Band-pass 0.5 to 8 Hz (zero phase, so peaks do not move): removes the slow baseline
       movement and the fastest noise.
    2. Take local maxima that are at least 60 / max_bpm s apart (no heart beats faster than that)
       and that stand out from their surroundings by at least rel_prominence times the typical
       height of the filtered signal (99th minus 1st percentile).
    """
    x = np.asarray(x, dtype=float)
    if fs <= 2 * high:
        raise ValueError("fs must be above twice the upper cut-off")
    if max_bpm <= 0 or rel_prominence <= 0:
        raise ValueError("max_bpm and rel_prominence must be positive")
    if len(x) < int(3 * fs):
        raise ValueError("need at least 3 s of signal")
    sos = butter(2, [low, high], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    span = np.percentile(y, 99) - np.percentile(y, 1)
    if span <= 0:
        return np.array([])
    peaks, _ = find_peaks(y, distance=max(1, int(fs * 60.0 / max_bpm)),
                          prominence=rel_prominence * span)
    return _refine(y, peaks) / fs


def _refine(y, peaks):
    """Peak position between samples: fit a parabola through the peak and its two neighbours.
    Without this, times are rounded to 1/fs, which biases the heart rate at fast rates (at 64 Hz
    and 180 bpm one sample is 5 % of the interval)."""
    peaks = peaks[(peaks > 0) & (peaks < len(y) - 1)]
    a, b, c = y[peaks - 1], y[peaks], y[peaks + 1]
    denom = a - 2 * b + c
    shift = np.where(denom < 0, 0.5 * (a - c) / np.where(denom < 0, denom, -1.0), 0.0)
    return peaks + np.clip(shift, -0.5, 0.5)


def heart_rate(peak_times):
    """Heart rate in beats per minute from peak times: (instantaneous values, median of them).

    The median is used because one missed or extra peak makes one value twice or half too big,
    and the median ignores such single mistakes. Fewer than 2 peaks give (empty, nan)."""
    peak_times = np.asarray(peak_times, dtype=float)
    if len(peak_times) < 2:
        return np.array([]), float("nan")
    inst = 60.0 / np.diff(peak_times)
    return inst, float(np.median(inst))


def match_beats(truth, found, tolerance=0.1):
    """Count true beats found (hit), true beats not found (missed) and found peaks that match no
    true beat (extra). A true beat and a peak match if they are within tolerance s; each is
    used once."""
    truth, found = np.asarray(truth, float), np.asarray(found, float)
    used = np.zeros(len(found), bool)
    hit = 0
    for t in truth:
        if len(found) == 0:
            break
        d = np.abs(found - t)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tolerance:
            used[j] = True
            hit += 1
    return {"hit": hit, "missed": len(truth) - hit, "extra": int((~used).sum())}
