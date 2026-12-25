"""Band-power features over time: relative power, band ratios, and smoothing."""
import numpy as np

from .bandpower import relative_band_powers
from .filtering import sliding_windows

FEATURES = ("rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha", "slow_fast")


def window_features(window, fs):
    """Features of one window, as a dict.

    rel_*: share of each band in the 0.5-30 Hz total (Day 1).
    theta_alpha: theta power / alpha power.
    slow_fast: (theta + alpha) power / beta power.
    Ratios are NaN if the bottom of the ratio has no power. Ratios of band powers do not change
    when the whole signal is scaled (electrode gain), so they need no calibration in uV.
    """
    rel = relative_band_powers(window, fs)
    out = {f"rel_{name}": value for name, value in rel.items()}
    out["theta_alpha"] = rel["theta"] / rel["alpha"] if rel["alpha"] > 0 else np.nan
    out["slow_fast"] = (rel["theta"] + rel["alpha"]) / rel["beta"] if rel["beta"] > 0 else np.nan
    return out


def feature_series(x, fs, window_s=8.0, step_s=1.0, keep=None):
    """Features for every sliding window.

    keep: optional boolean per window (for example from clean_window_flags on Day 3); windows
    where it is False get NaN instead of numbers. Returns (window centre times in s,
    array of shape (n_windows, len(FEATURES))). Columns follow FEATURES.
    """
    starts, windows = sliding_windows(x, fs, window_s, step_s)
    if keep is not None and len(keep) != len(starts):
        raise ValueError("keep needs one value per window")
    table = np.full((len(starts), len(FEATURES)), np.nan)
    for i, w in enumerate(windows):
        if keep is None or keep[i]:
            f = window_features(w, fs)
            table[i] = [f[name] for name in FEATURES]
    return starts + window_s / 2, table


def smooth(values, n):
    """Causal moving average over the last n windows, skipping NaN.

    "Causal" means a value uses only the present and the past, so a live device can do it.
    The price is a delay of about (n - 1) / 2 windows. A position with only NaN in its last n
    windows stays NaN. Works on a 1-D series or column by column on a 2-D table.
    """
    values = np.asarray(values, dtype=float)
    if n < 1 or int(n) != n:
        raise ValueError("n must be a positive integer")
    out = np.full(values.shape, np.nan)
    for i in range(len(values)):
        chunk = values[max(0, i - int(n) + 1):i + 1]
        valid = ~np.isnan(chunk)
        count = valid.sum(axis=0)
        total = np.where(valid, chunk, 0.0).sum(axis=0)
        out[i] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out
