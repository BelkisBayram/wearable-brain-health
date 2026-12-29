"""Heart rate from the spectrum of a PPG signal (windowed, no peak counting)."""
import numpy as np


def spectrum_hr(x, fs, low_bpm=40.0, high_bpm=200.0, pad_to=8192, harmonics=True):
    """Heart rate (bpm) of one window: the frequency of the strongest spectral peak.

    The window is de-trended (mean removed), multiplied by a Hann window (smooth edges, less
    leakage) and zero-padded to pad_to samples so the spectrum is sampled finely; the peak is then
    refined with a parabola. Only frequencies between low_bpm and high_bpm are searched.
    A pulse is not a pure sine: its 2nd harmonic (twice the rate) can be nearly as strong as the
    fundamental, and noise can make it win. With harmonics=True each candidate rate f is scored by
    the power at f plus the power at 2f, so the true rate (which has both) beats its own harmonic
    (which has nothing at 4f). harmonics=False takes the plain strongest peak.
    Also returns the peak's share of the power in that band (1 = pure tone, low = unclear)."""
    x = np.asarray(x, dtype=float)
    if len(x) < int(4 * fs):
        raise ValueError("need at least 4 s per window")
    if not 0 < low_bpm < high_bpm <= 60 * fs / 2:
        raise ValueError("bad bpm range")
    n = max(pad_to, len(x))
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs) * 60.0
    band = np.flatnonzero((f >= low_bpm) & (f <= high_bpm))
    if p[band].sum() <= 0:
        return float("nan"), 0.0
    score = p[band].copy()
    if harmonics:
        k2 = np.round(2 * f[band] / (f[1] - f[0])).astype(int)
        score += np.where(k2 < len(p), p[np.minimum(k2, len(p) - 1)], 0.0)
    k = band[np.argmax(score)]
    if 0 < k < len(p) - 1 and p[k - 1] < p[k] >= p[k + 1]:
        a, b, c = np.log(p[k - 1] + 1e-30), np.log(p[k] + 1e-30), np.log(p[k + 1] + 1e-30)
        d = a - 2 * b + c
        shift = 0.5 * (a - c) / d if d < 0 else 0.0
    else:
        shift = 0.0
    w = int(2 * n / len(x))  # +-2 unpadded bins: the width of a Hann-windowed line
    hr = f[k] + shift * (f[1] - f[0])
    return float(hr), float(p[max(k - w, 0):k + w + 1].sum() / p[band].sum())


def windowed_hr(x, fs, win=8.0, step=2.0, **kw):
    """Heart rate every `step` s from `win` s windows. Returns (window centre times, bpm, quality)."""
    x = np.asarray(x, dtype=float)
    w, s = int(win * fs), int(step * fs)
    if step <= 0 or len(x) < w:
        raise ValueError("signal shorter than one window, or bad step")
    starts = np.arange(0, len(x) - w + 1, s)
    out = [spectrum_hr(x[i:i + w], fs, **kw) for i in starts]
    return (starts + w / 2) / fs, np.array([o[0] for o in out]), np.array([o[1] for o in out])
