"""Day 2: heart rate from the spectrum vs from counting peaks.

ALL DATA IS SYNTHETIC (shapes, noise and rates are my own assumptions).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppg.peaks import detect_pulse_peaks, heart_rate
from ppg.spectrum import windowed_hr
from ppg.synthetic import synthetic_ppg

FS, SECONDS, RUNS, WIN = 64, 60, 20, 8.0
EDGE = 3.0  # windows must lie inside [3 s, 57 s]: the zero-phase filter is less reliable at the edges


def window_errors(hr, noise, runs=RUNS):
    """|HR error| of every 8 s window for: counting peaks, plain spectrum peak, spectrum + harmonic."""
    out = {"peaks": [], "spectrum": [], "spectrum+harmonic": []}
    for seed in range(runs):
        _, x, truth = synthetic_ppg(SECONDS, FS, hr, noise=noise, seed=seed)
        found = detect_pulse_peaks(x, FS)
        c, plain, _ = windowed_hr(x, FS, WIN, harmonics=False)
        _, harm, _ = windowed_hr(x, FS, WIN)
        for ci, a, b in zip(c, plain, harm):
            if ci - WIN / 2 < EDGE or ci + WIN / 2 > SECONDS - EDGE:
                continue
            m = (truth > ci - WIN / 2) & (truth < ci + WIN / 2)
            true_hr = 60.0 / np.mean(np.diff(truth[m]))
            f = found[(found > ci - WIN / 2) & (found < ci + WIN / 2)]
            out["peaks"].append(abs(heart_rate(f)[1] - true_hr))
            out["spectrum"].append(abs(a - true_hr))
            out["spectrum+harmonic"].append(abs(b - true_hr))
    return {k: np.array(v) for k, v in out.items()}


print(f"Day 2, SYNTHETIC PPG: {RUNS} recordings x {SECONDS} s at {FS} Hz, {WIN:.0f} s windows, "
      "mean |HR error| in bpm (share of windows off by more than 5 bpm)")
print("  true HR | noise sd |        peaks |     spectrum | spectrum+harmonic")
rows = []
for hr in (45, 70, 100, 140, 180):
    for noise in (0.05, 0.4, 1.2):
        e = window_errors(hr, noise)
        rows.append((hr, noise, e))
        cells = " | ".join(f"{v.mean():6.2f} ({100 * (v > 5).mean():3.0f} %)" for v in e.values())
        print(f"  {hr:7d} | {noise:8.2f} | {cells}")

print("  effect of noise (HR 70), same 3 methods:")
curve = []
for noise in (0.05, 0.2, 0.4, 0.8, 1.2):
    e = window_errors(70, noise)
    curve.append((noise, *[v.mean() for v in e.values()]))
    print(f"    noise sd {noise:4.2f}: " + ", ".join(f"{k} {v.mean():5.2f} bpm" for k, v in e.items()))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1.3]})
# (a) the spectrum of one window: fundamental and 2nd harmonic
t, x, truth = synthetic_ppg(60, FS, 100, noise=0.4, seed=0)
seg = x[:int(WIN * FS)]
n = 8192
p = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n)) ** 2
f = np.fft.rfftfreq(n, 1 / FS) * 60
ax[0].plot(f, p / p.max(), color="#1f77b4", lw=1)
ax[0].set_xlim(30, 330)
ax[0].axvline(100, color="#d95f02", ls="--", lw=1)
ax[0].text(103, 0.9, "true 100", color="#d95f02", fontsize=8)
ax[0].text(203, 0.55, "2nd\nharmonic", color="gray", fontsize=8)
ax[0].set_xlabel("rate (beats per minute)"); ax[0].set_ylabel("power (relative)")
ax[0].set_title("One 8 s window, 100 bpm, noise 0.4", fontsize=10)
# (b) error vs noise
nz = [c[0] for c in curve]
for j, (lab, col) in enumerate((("peaks", "#d95f02"), ("spectrum", "#7570b3"),
                                ("spectrum+harmonic", "#1f77b4")), start=1):
    ax[1].plot(nz, [c[j] for c in curve], "o-", color=col, label=lab)
ax[1].set_xlabel("noise sd (pulse height = 1)"); ax[1].set_ylabel("mean |HR error| (bpm)")
ax[1].set_title("HR 70: error vs noise", fontsize=10)
ax[1].legend(frameon=False, fontsize=8, loc="center right")
# (c) tracking a changing heart rate
ramp = lambda s: 60 + 90 * min(max((s - 10) / 40, 0), 1)
t, x, truth = synthetic_ppg(60, FS, ramp, noise=0.2, seed=5)
c, b, _ = windowed_hr(x, FS, WIN)
ax[2].plot(t, [ramp(s) for s in t], color="black", lw=1, label="true (simulated)")
ax[2].plot(c, b, "o-", color="#1f77b4", ms=3, lw=1, label="spectrum + harmonic, 8 s windows")
ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("heart rate (bpm)")
ax[2].set_title("Rate rising from 60 to 150 bpm, noise 0.2", fontsize=10)
ax[2].legend(frameon=False, fontsize=8)
for a in ax:
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("figures/day2_spectrum.png", dpi=150)
