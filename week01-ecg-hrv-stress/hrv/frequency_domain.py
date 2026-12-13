"""Frequency-domain heart rate variability (LF and HF power)."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import welch

BANDS = {"lf": (0.04, 0.15), "hf": (0.15, 0.40)}  # Hz


def rr_spectrum(r_times, resample_fs=4.0, segment_s=128.0):
    """Return (freqs in Hz, PSD in ms^2/Hz) of the RR series from R-peak times in s."""
    r_times = np.asarray(r_times, dtype=float)
    if r_times.size < 3 or r_times[-1] - r_times[1] < 120.0:
        raise ValueError("need at least 2 minutes of beats")
    beat_t = r_times[1:]  # each interval is placed at the beat that ends it
    rr = np.diff(r_times) * 1000.0
    # RR values arrive once per beat (uneven spacing); Welch needs an even grid.
    grid = np.arange(beat_t[0], beat_t[-1], 1.0 / resample_fs)
    even = CubicSpline(beat_t, rr)(grid)
    nperseg = min(int(segment_s * resample_fs), even.size)
    return welch(even, fs=resample_fs, nperseg=nperseg, nfft=4096, detrend="linear")


def band_power(freqs, psd, low, high):
    """Area under the PSD for low <= f < high, in ms^2."""
    inside = (freqs >= low) & (freqs < high)
    return float(np.sum(psd[inside]) * (freqs[1] - freqs[0]))


def frequency_domain_hrv(r_times):
    """Return LF power, HF power (ms^2) and their ratio."""
    freqs, psd = rr_spectrum(r_times)
    power = {name: band_power(freqs, psd, *edges) for name, edges in BANDS.items()}
    power["lf_hf"] = power["lf"] / power["hf"] if power["hf"] > 0 else float("nan")
    return power
