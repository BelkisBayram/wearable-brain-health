"""Day 1: synthetic PPG, pulse peak detection, heart rate.

ALL DATA IS SYNTHETIC (shapes, noise and rates are my own assumptions).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppg.peaks import detect_pulse_peaks, heart_rate, match_beats
from ppg.synthetic import synthetic_ppg

FS, SECONDS, RUNS = 64, 60, 20
EDGE = 3.0  # ignore the first and last 3 s: the zero-phase filter is less reliable there


def evaluate(hr, noise, runs=RUNS):
    hits = missed = extra = 0
    err = []
    for seed in range(runs):
        _, x, truth = synthetic_ppg(SECONDS, FS, hr, noise=noise, seed=seed)
        found = detect_pulse_peaks(x, FS)
        inside = lambda t: t[(t > EDGE) & (t < SECONDS - EDGE)]
        s = match_beats(inside(truth), inside(found))
        hits += s["hit"]; missed += s["missed"]; extra += s["extra"]
        true_hr = 60.0 / np.median(np.diff(truth))
        err.append(abs(heart_rate(inside(found))[1] - true_hr))
    return hits, missed, extra, float(np.mean(err)), float(np.max(err))


print(f"Day 1, SYNTHETIC PPG: {RUNS} recordings x {SECONDS} s at {FS} Hz per row, noise sd 0.05 "
      "(pulse height 1)")
print("  true HR | beats found | missed | extra | mean |HR error| (bpm) | worst (bpm)")
for hr in (45, 60, 80, 100, 140, 180):
    h, m, e, mean_err, worst = evaluate(hr, 0.05)
    print(f"  {hr:7d} | {h:5d}/{h + m:<5d} | {m:6d} | {e:5d} | {mean_err:20.2f} | {worst:10.2f}")

print("  effect of noise (HR 70):")
levels = (0.05, 0.2, 0.4, 0.8, 1.2)
curve = []
for noise in levels:
    h, m, e, mean_err, worst = evaluate(70, noise)
    curve.append((noise, m, e, mean_err))
    print(f"    noise sd {noise:4.2f}: missed {m:3d}, extra {e:3d} of {h + m} beats, "
          f"mean |HR error| {mean_err:.2f} bpm, worst {worst:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
t, x, truth = synthetic_ppg(12, FS, 75, noise=0.15, seed=3)
found = detect_pulse_peaks(x, FS)
ax[0].plot(t, x, color="#1f77b4", lw=1)
ax[0].plot(found, np.interp(found, t, x), "o", color="#d95f02", ms=5, label="detected peaks")
ax[0].plot(truth[truth < 12], np.full((truth < 12).sum(), x.min() - 0.15), "|", color="black", ms=8,
           label="true beats")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("PPG (arbitrary units)")
ax[0].set_title("Synthetic PPG at 75 bpm, noise sd 0.15", fontsize=10)
ax[0].legend(frameon=False, fontsize=8, loc="upper right")
n = [c[0] for c in curve]
ax[1].plot(n, [c[3] for c in curve], "o-", color="#1f77b4")
ax[1].set_xlabel("noise sd (pulse height = 1)"); ax[1].set_ylabel("mean |HR error| (bpm)")
ax[1].set_title("Synthetic data: error grows with noise", fontsize=10)
for a in ax:
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("figures/day1_ppg.png", dpi=150)
