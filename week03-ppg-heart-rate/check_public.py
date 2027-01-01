"""Day 5: the Day 1 and Day 2 estimators on REAL recordings (BIDMC, PhysioNet).

Downloads the first 10 recordings (about 30 MB) into ./data_bidmc (not committed). If the
download is blocked, the script says so and stops; it does not fake real results.
Reference = heart rate from the ECG (bedside monitor). No accelerometer exists in this dataset.
"""
import os
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppg.bidmc import BASE, load_recording, reference_hr
from ppg.peaks import detect_pulse_peaks, heart_rate
from ppg.spectrum import windowed_hr

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_bidmc")
IDS = [f"{i:02d}" for i in range(1, 11)]
WIN, STEP = 8.0, 2.0


def fetch(i):
    os.makedirs(DIR, exist_ok=True)
    paths = []
    for k in ("Signals", "Numerics"):
        p = os.path.join(DIR, f"bidmc_{i}_{k}.csv")
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"{BASE}bidmc_{i}_{k}.csv", p)
        paths.append(p)
    return paths


def evaluate(fs, x, rt, rhr):
    """Per 8 s window: (reference, peak-counting HR, spectrum HR, spectrum HR without harmonic rule)."""
    c, e_sp, _ = windowed_hr(x, fs, WIN, STEP)
    _, e_plain, _ = windowed_hr(x, fs, WIN, STEP, harmonics=False)
    found = detect_pulse_peaks(x, fs)
    rows = []
    for i, ci in enumerate(c):
        ref = reference_hr(rt, rhr, ci - WIN / 2, ci + WIN / 2)
        if np.isnan(ref):
            continue
        f = found[(found > ci - WIN / 2) & (found < ci + WIN / 2)]
        hp = heart_rate(f)[1] if len(f) > 2 else float("nan")  # fewer than 3 peaks: no estimate
        rows.append([ci, ref, hp, e_sp[i], e_plain[i]])
    return np.array(rows)


def main():
    res = {}
    for i in IDS:
        try:
            sp, npth = fetch(i)
        except Exception as e:  # blocked or offline
            print(f"Download failed ({type(e).__name__}: {e}). No real-data result produced.")
            sys.exit(1)
        fs, x, rt, rhr = load_recording(sp, npth)
        res[i] = evaluate(fs, x, rt, rhr)
    print(f"{'Rec':>4} {'windows':>7} {'ref HR range':>13} {'peaks':>14} {'spectrum':>14} {'no harmonic':>14}")
    allr = []
    for i, r in res.items():
        allr.append(r)
        e = np.abs(r[:, 2:] - r[:, [1]])
        cell = lambda v: f"{np.nanmean(v):5.2f} ({100 * np.mean(~(v <= 5)):3.0f} %)"
        print(f"{i:>4} {len(r):7d} {r[:,1].min():5.0f}-{r[:,1].max():<7.0f} "
              f"{cell(e[:,0]):>14} {cell(e[:,1]):>14} {cell(e[:,2]):>14}")
    a = np.vstack(allr)
    e = np.abs(a[:, 2:] - a[:, [1]])
    print(f"\nAll {len(a)} windows, {len(res)} recordings. Mean |error| bpm over windows with an estimate (share of windows off by more than 5 bpm or without estimate), median:")
    for n, col in zip(("counting peaks", "spectrum + harmonic", "spectrum, no harmonic rule"), e.T):
        print(f"  {n:28s} {np.nanmean(col):6.2f} ({100 * np.mean(~(col <= 5)):4.1f} %)  median {np.nanmedian(col):.2f}  no estimate {100 * np.isnan(col).mean():.1f} %")
    worst = max(res, key=lambda k: np.abs(res[k][:, 3] - res[k][:, 1]).mean())
    print("Worst recording for the spectrum:", worst)

    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    best = min(res, key=lambda k: np.abs(res[k][:, 3] - res[k][:, 1]).mean())
    for a_, k, ttl in ((ax[0], best, "best"), (ax[1], worst, "worst")):
        r = res[k]
        a_.plot(r[:, 0], r[:, 1], "k", label="ECG reference")
        a_.plot(r[:, 0], r[:, 2], ".", ms=3, label="counting peaks")
        a_.plot(r[:, 0], r[:, 3], "-", lw=1, label="spectrum + harmonic")
        a_.set(title=f"recording {k} ({ttl} for the spectrum)", xlabel="time (s)", ylabel="bpm")
        a_.legend(fontsize=8)
    ax[2].scatter(a[:, 1], a[:, 3], s=3, alpha=.4)
    lim = [30, 200]
    ax[2].plot(lim, lim, "k--", lw=1)
    ax[2].set(title="all windows: spectrum vs ECG", xlabel="ECG reference (bpm)", ylabel="PPG spectrum (bpm)")
    fig.tight_layout()
    fig.savefig("figures/day5_public.png", dpi=110)


if __name__ == "__main__":
    main()
