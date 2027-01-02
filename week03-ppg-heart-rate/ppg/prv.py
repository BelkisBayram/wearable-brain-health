"""Pulse rate variability (PRV) from PPG, compared with heart rate variability (HRV) from ECG.

HRV comes from the time between R peaks of the ECG (the electrical start of each beat). PRV comes from
the time between pulse peaks of the PPG (the pressure wave arriving at the finger). The pulse arrives
a little after the R peak (pulse arrival time, PAT, about 0.2 to 0.4 s) and that delay is not constant, so
PRV is not exactly HRV. This file measures how big the difference is.
"""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def detect_r_peaks(ecg, fs):
    """R-peak times in s: band-pass 5 to 18 Hz, squared slope, moving average, then the local maximum of the
    filtered ECG (same idea as the Week 01 detector)."""
    ecg = np.asarray(ecg, dtype=float)
    if len(ecg) < int(3 * fs):
        raise ValueError("need at least 3 s of signal")
    b, a = butter(2, [5, 18], btype="bandpass", fs=fs)
    y = filtfilt(b, a, ecg)
    w = int(0.12 * fs)
    energy = np.convolve(np.gradient(y) ** 2, np.ones(w) / w, mode="same")
    cand, _ = find_peaks(energy, height=0.3 * np.percentile(energy, 98), distance=int(0.3 * fs))
    half = int(0.08 * fs)
    out = []
    for c in cand:
        s = max(0, c - half)
        out.append(s + int(np.argmax(y[s:c + half + 1])))
    return np.unique(out) / fs


def estimate_delay(r_times, p_times, lo=0.05, hi=1.2, bin_s=0.02):
    """Typical delay (s) from an R peak to its pulse peak, read from the data.

    For every R peak, list the delays to all pulse peaks within lo..hi s and make a histogram. The true delay
    is the tallest bar. A delay one beat longer also fits (the next pulse), so the shortest bar that is at
    least 90 % as tall as the tallest is taken. Needed because the delay in a recording is not known
    in advance (on BIDMC it is about 0.6 s, far more than the 0.2 to 0.4 s of a finger pulse in textbooks)."""
    r, p = np.asarray(r_times, float), np.asarray(p_times, float)
    d = []
    for rk in r:
        j0, j1 = np.searchsorted(p, [rk + lo, rk + hi])
        d.extend(p[j0:j1] - rk)
    if len(d) == 0:
        return float("nan")
    edges = np.arange(lo, hi + bin_s, bin_s)
    h, e = np.histogram(d, bins=edges)
    first = int(np.flatnonzero(h >= 0.9 * h.max())[0])
    return float(np.median([x for x in d if e[first] <= x < e[first + 1]]))


def pair_beats(r_times, p_times, delay, tol=0.15):
    """For each R peak, the pulse peak closest to r + delay, if it is within tol s; otherwise nan. A pulse
    peak is given to one R peak only (the closer one). Returns one pulse time (or nan) per R peak."""
    r, p = np.asarray(r_times, float), np.asarray(p_times, float)
    out = np.full(len(r), np.nan)
    if len(p) == 0 or not np.isfinite(delay):
        return out
    best = {}
    for k, rk in enumerate(r):
        j = int(np.argmin(np.abs(p - (rk + delay))))
        err = abs(p[j] - (rk + delay))
        if err <= tol and (j not in best or err < best[j][0]):
            best[j] = (err, k)
    for j, (_, k) in best.items():
        out[k] = p[j]
    return out


def beat_intervals(r_times, pulse_times, lo_ms=300.0, hi_ms=2000.0, tol=0.2, neighbours=5):
    """Matching intervals from consecutive beats that have both an R peak and a pulse peak.

    Returns a dict with arrays: k (index of the first beat), t (time of the first R peak), rr and pp (ms).
    A beat pair is dropped when either interval is outside lo_ms to hi_ms, or when the ECG interval is more
    than tol (20 %) away from the median of its `neighbours` neighbours on each side (missed or extra
    R peaks, ectopic beats). Only the ECG is used to judge 'normal', so PPG mistakes are not hidden."""
    r = np.asarray(r_times, float)
    pt = np.asarray(pulse_times, float)
    if len(r) != len(pt):
        raise ValueError("one pulse time (or nan) per R peak is needed")
    rr_all = np.diff(r) * 1000.0
    pp_all = np.diff(pt) * 1000.0
    keep = np.isfinite(pp_all) & (rr_all >= lo_ms) & (rr_all <= hi_ms) & (pp_all >= lo_ms) & (pp_all <= hi_ms)
    for i in range(len(rr_all)):
        nb = rr_all[max(0, i - neighbours):i + neighbours + 1]
        if abs(rr_all[i] - np.median(nb)) > tol * np.median(nb):
            keep[i] = False
    k = np.flatnonzero(keep)
    return {"k": k, "t": r[k], "rr": rr_all[k], "pp": pp_all[k]}


def drop_disagreeing(iv, max_diff_ms=50.0):
    """Keep only the beat pairs where the PPG and ECG intervals differ by at most max_diff_ms.
    This uses the ECG to clean the PPG, so it is NOT something a watch could do: it shows what is left
    when only the physical difference (pulse delay variation) remains and detection mistakes are removed."""
    m = np.abs(iv["pp"] - iv["rr"]) <= max_diff_ms
    return {key: v[m] for key, v in iv.items()}


def hrv_metrics(intervals_ms, k=None):
    """Mean HR (bpm), SDNN and RMSSD (ms). Successive differences (RMSSD) are taken only between intervals
    that are neighbours in time (k, k+1), so a gap does not create a fake jump. Needs 3 or more intervals."""
    x = np.asarray(intervals_ms, float)
    if len(x) < 3:
        raise ValueError("need at least 3 intervals")
    k = np.arange(len(x)) if k is None else np.asarray(k)
    adj = np.diff(k) == 1
    d = np.diff(x)[adj]
    return {"mean_hr": 60000.0 / x.mean(), "sdnn": float(x.std(ddof=1)),
            "rmssd": float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")}


def segment_metrics(iv, seg_s=60.0, min_beats=30):
    """Cut the matched intervals into consecutive seg_s s segments; in each segment with at least min_beats
    intervals return the metrics from the ECG (rr) and from the PPG (pp). Returns a list of dicts."""
    out = []
    if len(iv["t"]) == 0:
        return out
    seg = np.floor((iv["t"] - iv["t"][0]) / seg_s).astype(int)
    for s in np.unique(seg):
        m = seg == s
        if m.sum() < min_beats:
            continue
        e = hrv_metrics(iv["rr"][m], iv["k"][m])
        p = hrv_metrics(iv["pp"][m], iv["k"][m])
        out.append({"n": int(m.sum()), "ecg": e, "ppg": p})
    return out
