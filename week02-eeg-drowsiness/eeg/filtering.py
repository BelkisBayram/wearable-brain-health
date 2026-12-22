"""Clean a raw EEG trace and cut it into sliding windows."""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def bandpass(x, fs, low=0.5, high=40.0, order=4):
    """Keep low..high Hz (Butterworth, zero phase = run forwards then backwards).

    Zero phase means no time shift, which is fine offline. A live device can only
    run forwards, which delays the signal slightly.
    """
    if not 0 < low < high < fs / 2:
        raise ValueError("need 0 < low < high < fs/2")
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float))


def notch(x, fs, freq=50.0, q=30.0):
    """Remove a narrow band around the mains frequency (-3 dB width = freq/q Hz)."""
    if not 0 < freq < fs / 2:
        raise ValueError("mains frequency must be below fs/2")
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, np.asarray(x, dtype=float))


def clean(x, fs, mains=50.0):
    """Notch out mains hum, then band-pass 0.5-40 Hz."""
    return bandpass(notch(x, fs, mains), fs)


def sliding_windows(x, fs, window_s=8.0, step_s=1.0):
    """Cut x into overlapping windows.

    Returns (start times in s, array of shape (n_windows, window_samples)).
    Only complete windows are returned; a signal shorter than one window gives none.
    """
    x = np.asarray(x, dtype=float)
    size, step = int(round(window_s * fs)), int(round(step_s * fs))
    if x.ndim != 1 or size < 1 or step < 1:
        raise ValueError("need a 1-D signal and positive window and step")
    starts = np.arange(0, x.size - size + 1, step)
    windows = np.stack([x[s:s + size] for s in starts]) if starts.size else np.empty((0, size))
    return starts / fs, windows
