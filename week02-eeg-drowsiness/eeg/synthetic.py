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
