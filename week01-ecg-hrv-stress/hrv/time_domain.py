"""Time-domain heart rate variability from R-peak times."""
import numpy as np


def rr_intervals(r_times):
    """RR intervals in milliseconds from R-peak times in seconds."""
    return np.diff(np.asarray(r_times, dtype=float)) * 1000.0


def time_domain_hrv(rr_ms):
    """Return mean HR (bpm), SDNN (ms), RMSSD (ms) and pNN50 (%)."""
    rr = np.asarray(rr_ms, dtype=float)
    if rr.size < 2:
        raise ValueError("need at least two RR intervals")
    diff = np.diff(rr)
    return {
        "mean_hr": 60000.0 / rr.mean(),
        "sdnn": rr.std(ddof=1),
        "rmssd": np.sqrt(np.mean(diff ** 2)),
        # rounding keeps floating-point noise from counting an exact 50 ms step
        "pnn50": 100.0 * np.mean(np.round(np.abs(diff), 6) > 50.0),
    }
