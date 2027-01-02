"""Reader for the BIDMC PPG and Respiration dataset (PhysioNet, CSV version).

Each recording has two files: `bidmc_NN_Signals.csv` (125 Hz: RESP, PLETH, V, AVR, II) and
`bidmc_NN_Numerics.csv` (1 Hz: HR, PULSE, RESP, SpO2). PLETH is a fingertip PPG; HR is the
heart rate the bedside monitor computed from the ECG, which is the reference used here.
"""
import numpy as np

BASE = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/"


def _read(path):
    """Read a CSV with a header line; returns (column names, float array)."""
    with open(path) as f:
        names = [c.strip() for c in f.readline().split(",")]
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim != 2 or data.shape[1] != len(names):
        raise ValueError(f"{path}: unexpected layout")
    return names, data


def load_recording(signals_path, numerics_path):
    """Return (fs, pleth, ref_times, ref_hr): the PPG, and the monitor's ECG heart rate once per second."""
    names, sig = _read(signals_path)
    t = sig[:, 0]
    if len(t) < 2:
        raise ValueError("signal too short")
    # times are rounded to 1 ms, so the median step is wrong (0.01 instead of 0.008): use the whole span
    fs = (len(t) - 1) / float(t[-1] - t[0])
    pleth = sig[:, [n.startswith("PLETH") for n in names].index(True)]
    nn, num = _read(numerics_path)
    hr = num[:, [n.startswith("HR") for n in nn].index(True)]
    return fs, pleth, num[:, 0], hr


def reference_hr(ref_times, ref_hr, t0, t1):
    """Mean reference heart rate over [t0, t1); nan if it has fewer than half the expected samples
    or any invalid (non-positive or nan) value, which is how the monitor marks a lost reading."""
    m = (ref_times >= t0) & (ref_times < t1)
    v = ref_hr[m]
    if m.sum() < 0.5 * (t1 - t0) or np.any(~np.isfinite(v)) or np.any(v <= 0):
        return float("nan")
    return float(v.mean())


def load_ecg_ppg(signals_path):
    """Return (fs, pleth, ecg): the fingertip PPG and ECG lead II of one BIDMC recording, same clock."""
    names, sig = _read(signals_path)
    t = sig[:, 0]
    if len(t) < 2:
        raise ValueError("signal too short")
    fs = (len(t) - 1) / float(t[-1] - t[0])
    col = lambda p: [n.startswith(p) for n in names].index(True)
    return fs, sig[:, col("PLETH")], sig[:, col("II")]
