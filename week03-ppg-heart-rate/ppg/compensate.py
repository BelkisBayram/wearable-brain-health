"""Motion-compensated heart rate: use the accelerometer as a reference and subtract what it explains.

Idea: the accelerometer measures the arm movement but not the pulse. Whatever part of the PPG can
be predicted from the accelerometer is motion; what is left is (mostly) pulse. Per window we fit
PPG ~ a1*acc_x + a2*acc_y + a3*acc_z (+ delayed copies, + a constant) by least squares and keep the residual.
"""
import numpy as np

from .spectrum import spectrum_hr


def remove_motion(x, acc, lags=(0,)):
    """Return x minus its least-squares fit on the accelerometer axes (and their delayed copies).

    x: PPG window, shape (N,). acc: shape (3, N). lags: delays in samples (>= 0) added as extra
    regressors, so a delayed motion artifact can be matched too. The constant is fitted and removed,
    so the output has zero mean. Also returns the share of the PPG power the fit removed."""
    x = np.asarray(x, dtype=float)
    acc = np.asarray(acc, dtype=float)
    if acc.ndim != 2 or acc.shape[1] != len(x):
        raise ValueError("acc must have shape (axes, len(x))")
    if min(lags) < 0 or max(lags) >= len(x) // 4:
        raise ValueError("lags must be >= 0 and short compared to the window")
    cols = [np.ones(len(x))]
    for lag in lags:
        for a in acc:
            cols.append(np.concatenate([np.full(lag, a[0]), a[:len(a) - lag]]))
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    fit_motion = A[:, 1:] @ coef[1:]
    resid = x - x.mean() - (fit_motion - fit_motion.mean())
    return resid, float(1 - resid.var() / x.var()) if x.var() > 0 else 0.0


def compensated_hr(x, acc, fs, win=8.0, step=2.0, lags=(0,), **kw):
    """Like windowed_hr, but each window first has its accelerometer-explained part removed.
    Returns (window centre times, bpm, share of power removed)."""
    x = np.asarray(x, dtype=float)
    w, s = int(win * fs), int(step * fs)
    if step <= 0 or len(x) < w or acc.shape != (3, len(x)):
        raise ValueError("bad window/step, or acc shape does not match x")
    starts = np.arange(0, len(x) - w + 1, s)
    est, removed = [], []
    for i in starts:
        r, share = remove_motion(x[i:i + w], acc[:, i:i + w], lags)
        est.append(spectrum_hr(r, fs, **kw)[0])
        removed.append(share)
    return (starts + w / 2) / fs, np.array(est), np.array(removed)
