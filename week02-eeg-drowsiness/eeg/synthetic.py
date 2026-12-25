"""Synthetic single-channel EEG with a controllable alpha rhythm (not real brain data)."""
import numpy as np


def _shaped_noise(n, fs, rng, gain):
    """White noise whose spectrum is multiplied by gain(freqs), scaled to RMS 1."""
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * gain(freqs), n)
    return x / np.std(x)


def synthetic_eeg(duration=60.0, fs=250, alpha_rms=4.0, background_rms=8.0, seed=0):
    """Return (time in s, EEG in microvolts).

    The signal is the sum of two parts:
    * background: noise with power falling as 1/f above 0.5 Hz, like resting EEG;
    * alpha: noise limited to 8.5-11.5 Hz, so it grows and fades like real alpha.
    alpha_rms and background_rms set the size of each part in microvolts.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    background = _shaped_noise(
        n, fs, rng, lambda f: np.where(f >= 0.5, 1.0 / np.sqrt(np.maximum(f, 0.5)), 0.0))
    alpha = _shaped_noise(
        n, fs, rng, lambda f: ((f >= 8.5) & (f <= 11.5)).astype(float))
    return np.arange(n) / fs, background_rms * background + alpha_rms * alpha


def add_mains(x, fs, amplitude=20.0, freq=50.0):
    """Add power-line hum (50 Hz in Turkey/Europe) of the given amplitude in microvolts."""
    t = np.arange(len(x)) / fs
    return x + amplitude * np.sin(2 * np.pi * freq * t)


def add_drift(x, fs, amplitude=60.0, freq=0.2):
    """Add slow baseline drift (sweat, electrode movement) as a slow sine in microvolts."""
    t = np.arange(len(x)) / fs
    return x + amplitude * np.sin(2 * np.pi * freq * t)


def add_blinks(x, fs, times, amplitude=120.0, width=0.3):
    """Add eye blinks (a smooth positive bump, as seen on a forehead electrode).

    times: blink centres in s. Each blink is a raised-cosine bump `width` s long and
    `amplitude` microvolts high. The shape and size are my own simplification.
    """
    x = np.array(x, dtype=float)
    half = int(round(width * fs / 2))
    bump = amplitude * 0.5 * (1 + np.cos(np.pi * np.arange(-half, half + 1) / half))
    for t in times:
        c = int(round(t * fs))
        lo, hi = max(c - half, 0), min(c + half + 1, x.size)
        x[lo:hi] += bump[lo - (c - half):hi - (c - half)]
    return x


def add_muscle(x, fs, bursts, rms=10.0, seed=0):
    """Add muscle (EMG) bursts: noise limited to 30-100 Hz with a smooth on/off envelope.

    bursts: list of (start s, duration s). rms is the microvolt size at the burst's peak.
    """
    rng = np.random.default_rng(seed)
    x = np.array(x, dtype=float)
    for start, dur in bursts:
        lo, hi = int(round(start * fs)), min(int(round((start + dur) * fs)), x.size)
        n = hi - lo
        if n < 2:
            continue
        noise = _shaped_noise(n, fs, rng, lambda f: ((f >= 30) & (f <= 100)).astype(float))
        x[lo:hi] += rms * np.hanning(n) * noise
    return x


def _envelope(knots, n, fs):
    """Piecewise-linear level over time from [(time s, value), ...], one value per sample."""
    times, values = zip(*knots)
    return np.interp(np.arange(n) / fs, times, values)


def synthetic_state_eeg(duration, fs, theta, alpha, beta, background_rms=8.0, seed=0):
    """Synthetic EEG whose theta, alpha and beta rhythms change size over time.

    theta, alpha, beta: lists of (time s, RMS in microvolts) points; the size moves in straight
    lines between them. Each rhythm is noise limited to 4.5-7.5, 8.5-11.5 and 14-28 Hz, on top of
    the same 1/f background as synthetic_eeg. These bands and sizes are my own simplification of
    "alert" and "drowsy" EEG, not measured from people. Returns (time in s, EEG in microvolts).
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    background = _shaped_noise(
        n, fs, rng, lambda f: np.where(f >= 0.5, 1.0 / np.sqrt(np.maximum(f, 0.5)), 0.0))
    x = background_rms * background
    for knots, (lo, hi) in ((theta, (4.5, 7.5)), (alpha, (8.5, 11.5)), (beta, (14.0, 28.0))):
        rhythm = _shaped_noise(n, fs, rng, lambda f, lo=lo, hi=hi: ((f >= lo) & (f <= hi)).astype(float))
        x = x + _envelope(knots, n, fs) * rhythm
    return np.arange(n) / fs, x
