"""Day 3: how much does arm motion hurt heart-rate estimates?

ALL DATA IS SYNTHETIC (heart, motion and the way motion leaks into the PPG are my assumptions).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppg.motion import add_motion_artifact, synthetic_accel
from ppg.peaks import detect_pulse_peaks, heart_rate
from ppg.spectrum import windowed_hr
from ppg.synthetic import synthetic_ppg

FS, SECONDS, RUNS, WIN, EDGE = 64, 60, 20, 8.0, 3.0
CADENCES = (1.5, 2.0, 2.5)  # steps per second: brisk walk, jog, run
NEAR = 3.0  # bpm: "on a motion line"
FAR = 8.0   # bpm: only count windows whose true HR is at least this far from every motion line


def run(hr, strength, cadence, seed):
    """One recording -> list of (|err peaks|, |err spectrum|, estimate on a motion line while truth is far from all)."""
    t, clean, truth = synthetic_ppg(SECONDS, FS, hr, noise=0.05, seed=seed)
    acc, lines = synthetic_accel(SECONDS, FS, cadence, seed=seed + 1000)
    x = add_motion_artifact(clean, acc, strength, seed=seed + 2000)
    found = detect_pulse_peaks(x, FS)
    c, est, _ = windowed_hr(x, FS, WIN)
    out = []
    for ci, e in zip(c, est):
        if ci - WIN / 2 < EDGE or ci + WIN / 2 > SECONDS - EDGE:
            continue
        m = (truth > ci - WIN / 2) & (truth < ci + WIN / 2)
        true_hr = 60.0 / np.mean(np.diff(truth[m]))
        f = found[(found > ci - WIN / 2) & (found < ci + WIN / 2)]
        motion_bpm = 60 * lines(np.linspace(ci - WIN / 2, ci + WIN / 2, 9)).ravel()
        far = np.abs(motion_bpm - true_hr).min() >= FAR
        # a harmonic of the arm swing or step rate (up to 2x) may also look like a pulse
        locked = far and abs(e - true_hr) > 5 and np.abs(motion_bpm - e).min() < NEAR
        out.append((abs(heart_rate(f)[1] - true_hr), abs(e - true_hr), locked, far))
    return out


def sweep(hr, strength):
    rows = [r for cad in CADENCES for s in range(RUNS) for r in run(hr, strength, cad, s)]
    a = np.array(rows, dtype=float)
    far = a[:, 3] == 1
    return a[:, 0], a[:, 1], a[far, 2], far.sum(), len(a)


print(f"Day 3, SYNTHETIC PPG + accelerometer: {RUNS} recordings x {len(CADENCES)} step rates "
      f"{CADENCES} x {SECONDS} s at {FS} Hz, {WIN:.0f} s windows, noise sd 0.05")
print("  mean |HR error| in bpm (share of windows off by more than 5 bpm); 'on motion' = share of windows,")
print(f"  among those whose true HR is >= {FAR:.0f} bpm from every motion line, that are wrong AND sit on a motion line")
print("  true HR | motion strength |        peaks |     spectrum | on motion | windows (far/all)")
table, curve = [], []
for hr in (70, 100, 140):
    for strength in (0, 0.25, 0.5, 1, 2, 4):
        pk, sp, lk, nfar, n = sweep(hr, strength)
        table.append((hr, strength, pk, sp, lk))
        print(f"  {hr:7d} | {strength:15.2f} | {pk.mean():6.2f} ({100 * (pk > 5).mean():3.0f} %) | "
              f"{sp.mean():6.2f} ({100 * (sp > 5).mean():3.0f} %) | {100 * lk.mean() if len(lk) else float('nan'):6.0f} %   | {nfar}/{n}")

# figure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
t, clean, truth = synthetic_ppg(60, FS, 100, noise=0.05, seed=3)
acc, lines = synthetic_accel(60, FS, 2.0, seed=1003)
x = add_motion_artifact(clean, acc, 2.0, seed=2003)
sel = (t > 20) & (t < 28)
ax[0].plot(t[sel], x[sel], color="#d95f02", lw=1, label="PPG + motion (strength 2)")
ax[0].plot(t[sel], clean[sel] - 4, color="#1f77b4", lw=1, label="clean PPG")
ax[0].plot(t[sel], acc[0][sel] - 8, color="gray", lw=1, label="accelerometer x")
ax[0].set_yticks([]); ax[0].set_xlabel("time (s)"); ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
ax[0].set_title("8 s of signal, true HR 100 bpm", fontsize=10)
seg = x[int(20 * FS):int(28 * FS)]
n = 8192
p = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n)) ** 2
f = np.fft.rfftfreq(n, 1 / FS) * 60
ax[1].plot(f, p / p.max(), color="#d95f02", lw=1)
ax[1].set_xlim(30, 330)
ax[1].axvline(100, color="#1f77b4", ls="--", lw=1)
ax[1].text(97, 0.6, "true HR 100", color="#1f77b4", fontsize=8, ha="right")
for fm in 60 * lines(24.0):
    ax[1].axvline(fm, color="gray", ls=":", lw=1)
ax[1].text(128, 0.55, "dotted: motion lines\n(arm swing, step, 2x step)", color="gray", fontsize=8)
ax[1].set_xlabel("rate (beats or cycles per minute)"); ax[1].set_ylabel("power (relative)")
ax[1].set_title("Spectrum of that window", fontsize=10)
for hr, col in ((70, "#1b9e77"), (100, "#7570b3"), (140, "#1f77b4")):
    rows = [r for r in table if r[0] == hr]
    ax[2].plot([r[1] for r in rows], [r[3].mean() for r in rows], "o-", color=col, label=f"spectrum, HR {hr}")
ax[2].plot([r[1] for r in table if r[0] == 100], [r[2].mean() for r in table if r[0] == 100], "s--",
           color="#d95f02", label="peaks, HR 100")
ax[2].set_xscale("symlog", linthresh=0.25); ax[2].set_xlabel("motion strength (artifact rms / pulse rms)")
ax[2].set_ylabel("mean |HR error| (bpm)"); ax[2].set_title("Error vs motion", fontsize=10)
ax[2].legend(frameon=False, fontsize=7)
for a in ax:
    for sp_ in ("top", "right"):
        a.spines[sp_].set_visible(False)
fig.tight_layout()
fig.savefig("figures/day3_motion.png", dpi=150)
