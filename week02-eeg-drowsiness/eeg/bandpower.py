"""Power of the classic EEG frequency bands."""
import numpy as np
from scipy.signal import welch

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0),
         "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}  # Hz


def spectrum(x, fs, window_s=4.0):
    """Welch power spectral density: (freqs in Hz, PSD in uV^2/Hz)."""
    x = np.asarray(x, dtype=float)
    nperseg = int(round(window_s * fs))
    if x.ndim != 1 or x.size < nperseg:
        raise ValueError(f"need a 1-D signal of at least {window_s} s")
    return welch(x, fs=fs, nperseg=nperseg)


def band_powers(x, fs):
    """Absolute power of each band in uV^2 (low edge included, high edge not)."""
    freqs, psd = spectrum(x, fs)
    step = freqs[1] - freqs[0]
    return {name: float(np.sum(psd[(freqs >= lo) & (freqs < hi)]) * step)
            for name, (lo, hi) in BANDS.items()}


def relative_band_powers(x, fs):
    """Each band as a fraction of the total 0.5-30 Hz power."""
    power = band_powers(x, fs)
    total = sum(power.values())
    if total <= 0:
        raise ValueError("signal has no power between 0.5 and 30 Hz")
    return {name: value / total for name, value in power.items()}
