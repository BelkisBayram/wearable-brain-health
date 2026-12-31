"""Day 4: use the accelerometer as a reference to cancel motion before estimating heart rate.

ALL DATA IS SYNTHETIC. Two couplings: 'linear' (Day 3, the easy case) and 'harder' (a delay of
0.1 s and saturation, which a plain linear fit cannot match exactly).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppg.compensate import compensated_hr, remove_motion
from ppg.motion import add_motion_artifact, synthetic_accel
from ppg.peaks import detect_pulse_peaks, heart_rate
from ppg.spectrum import windowed_hr
from ppg.synthetic import synthetic_ppg

FS, SECONDS, RUNS, WIN, EDGE = 64, 60, 20, 8.0, 3.0
CADENCES = (1.5, 2.0, 2.5)
LAGS = (0, 3, 6, 9)  # 0 to 0.14 s, used for the harder coupling


def harder(clean, acc, strength, seed):
    """Delay each axis by 0.1 s, squash with tanh (saturation), then scale like add_motion_artifact."""
    d = int(0.1 * FS)
    delayed = np.concatenate([np.zeros((3, d)), acc[:, :-d]], axis=1)
    return add_motion_artifact(clean, np.tanh(1.5 * delayed), strength, seed=seed)


def run(hr, strength, cadence, seed, coupling):
    t, clean, truth = synthetic_ppg(SECONDS, FS, hr, noise=0.05, seed=seed)
    acc, lines = synthetic_accel(SECONDS, FS, cadence, seed=seed + 1000)
    if coupling == "linear":
        x = add_motion_artifact(clean, acc, strength, seed=seed + 2000)
    else:
        x = harder(clean, acc, strength, seed + 2000)
    found = detect_pulse_peaks(x, FS)
    c, e_sp, _ = windowed_hr(x, FS, WIN)
    _, e_c0, _ = compensated_hr(x, acc, FS, WIN)
    _, e_cl, _ = compensated_hr(x, acc, FS, WIN, lags=LAGS)
    out = []
    for i, ci in enumerate(c):
        if ci - WIN / 2 < EDGE or ci + WIN / 2 > SECONDS - EDGE:
            continue
        m = (truth > ci - WIN / 2) & (truth < ci + WIN / 2)
        true_hr = 60.0 / np.mean(np.diff(truth[m]))
        f = found[(found > ci - WIN / 2) & (found < ci + WIN / 2)]
        out.append([abs(heart_rate(f)[1] - true_hr), abs(e_sp[i] - true_hr),
                    abs(e_c0[i] - true_hr), abs(e_cl[i] - true_hr)])
    return out


def sweep(hr, strength, coupling, cadences=CADENCES):
    a = np.array([r for cad in cadences for s in range(RUNS) for r in run(hr, strength, cad, s, coupling)])
    return a, len(a)


def cell(v):
    return f"{v.mean():6.2f} ({100 * (v > 5).mean():3.0f} %)"


print(f"Day 4, SYNTHETIC: {RUNS} recordings x {len(CADENCES)} step rates x {SECONDS} s at {FS} Hz, {WIN:.0f} s windows, noise sd 0.05")
print("  mean |HR error| in bpm (share of windows off by more than 5 bpm)")
results = {}
for coupling in ("linear", "harder"):
    print(f"\n  coupling = {coupling}")
    print("  true HR | strength |        peaks |     spectrum | compensated  | comp. + lags | windows")
    for hr in (70, 100, 140):
        for strength in (0.5, 1, 2, 4):
            a, n = sweep(hr, strength, coupling)
            results[(coupling, hr, strength)] = a
            print(f"  {hr:7d} | {strength:8.1f} | " + " | ".join(cell(a[:, k]) for k in range(4)) + f" | {n}")

# Worst case for compensation: heart rate sits ON a motion line (step rate 2.0 Hz = 120 bpm, linear coupling)
print("\n  heart rate ON a motion line (step rate 2.0/s -> lines at 60, 120, 240 bpm; linear coupling, strength 1)")
print("  true HR |        peaks |     spectrum | compensated  | comp. + lags | windows")
near = {}
for hr in (60, 120, 90):
    a, n = sweep(hr, 1, "linear", cadences=(2.0,))
    near[hr] = a
    print(f"  {hr:7d} | " + " | ".join(cell(a[:, k]) for k in range(4)) + f" | {n}")
print("  (the step rate drifts about 5 %, so windows only partly sit on the line; 90 bpm is a control, away from the lines)")

# figure
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
t, clean, truth = synthetic_ppg(60, FS, 100, noise=0.05, seed=3)
acc, lines = synthetic_accel(60, FS, 2.0, seed=1003)
x = add_motion_artifact(clean, acc, 2.0, seed=2003)
c, e_sp, _ = windowed_hr(x, FS)
_, e_c, _ = compensated_hr(x, acc, FS)
sel = slice(int(20 * FS), int(28 * FS))
r, share = remove_motion(x[int(20 * FS):int(28 * FS)], acc[:, int(20 * FS):int(28 * FS)])
ax[0].plot(t[sel], x[sel], color="#d95f02", lw=1, label="PPG + motion (strength 2)")
ax[0].plot(t[sel], r - 5, color="#1b9e77", lw=1, label="after removing the accelerometer part")
ax[0].plot(t[sel], clean[sel] - clean.mean() - 10, color="#1f77b4", lw=1, label="clean PPG (truth)")
ax[0].set_yticks([]); ax[0].set_xlabel("time (s)")
ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
ax[0].set_title("8 s window, true HR 100 bpm", fontsize=10)
ax[1].axhline(100, color="#1f77b4", ls="--", lw=1)
ax[1].plot(c, e_sp, "o-", color="#d95f02", ms=3, lw=1, label="spectrum")
ax[1].plot(c, e_c, "o-", color="#1b9e77", ms=3, lw=1, label="compensated")
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("estimated HR (bpm)"); ax[1].set_title("Estimate over one recording", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
for coupling, ls in (("linear", "-"), ("harder", "--")):
    for k, col, lab in ((1, "#d95f02", "spectrum"), (2, "#1b9e77", "compensated")):
        ys = [results[(coupling, 100, s)][:, k].mean() for s in (0.5, 1, 2, 4)]
        ax[2].plot([0.5, 1, 2, 4], ys, "o" + ls, color=col, label=f"{lab}, {coupling} coupling")
ax[2].set_xscale("log"); ax[2].set_xlabel("motion strength"); ax[2].set_ylabel("mean |HR error| (bpm)")
ax[2].set_title("Error vs motion, HR 100", fontsize=10); ax[2].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
for a_ in ax:
    for s_ in ("top", "right"):
        a_.spines[s_].set_visible(False)
fig.tight_layout()
fig.savefig("figures/day4_compensated.png", dpi=150)
