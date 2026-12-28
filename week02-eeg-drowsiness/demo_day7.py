"""Day 7: the embedded C detector, trained and tested on simulated people.

ALL DATA IS SYNTHETIC. Every range is my own assumption (see eeg/people.py), not measured from
people. Steps: (1) check the C filters against scipy, (2) train a model on features computed by the
C code itself, (3) test it on people not used for training, (4) check blink rejection and size.
Writes embedded/eeg_model.h and figures/day7_embedded.png.
"""
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eeg.classify import balanced_accuracy, fit_logistic, predict_proba
from eeg.people import simulated_person
from eeg.streaming import (CAL_S, COMPILER, EMBEDDED, make_model, reference_band_powers,
                           run_stream, state_size)
from eeg.synthetic import add_blinks, synthetic_eeg

FS, TOTAL, DROWSY_FROM = 250, 360.0, 240.0


def people(n, seed, first_id):
    """Simulated people run through the C code with a dummy model (we only want its features)."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        x, g = simulated_person(rng, FS, TOTAL, DROWSY_FROM, seed=first_id + i)
        out.append(dict(x=x, g=g, res=run_stream(x, FS)))
    return out


def table(person):
    """Features (baseline-subtracted), labels, scored-flag per window, from the C results."""
    res = person["res"]
    ends = np.array([r["end_second"] for r in res])
    ok = np.array([r["status"] != "rejected" for r in res])
    F = np.array([r["feat"] for r in res])
    cal = ok & (ends <= CAL_S)
    F = F - F[cal].mean(axis=0)                       # same rule as the C code: mean of calibration
    y = np.where(ends <= DROWSY_FROM, 0.0, np.where(ends - 8 >= DROWSY_FROM, 1.0, np.nan))
    return F, y, ok & (ends > CAL_S) & np.isfinite(y), ends


def stack(ps):
    t = [table(p) for p in ps]
    return (np.vstack([a[0][a[2]] for a in t]), np.concatenate([a[1][a[2]] for a in t]))


train = people(20, 0, 1000)      # same 20 people as Day 6 (same random draws), now through C
print("Day 7, SYNTHETIC data. Embedded C detector (single-precision, one sample at a time).")

# 1. C against scipy double-precision reference
worst = 0.0
for p in train[:5]:
    ends, ref = reference_band_powers(p["x"], FS)
    got = np.array([r["power"] for r in p["res"]])
    worst = max(worst, float(np.max(np.abs(got / ref - 1))))
print(f"1. C band power vs scipy reference (5 people x 360 s): largest relative difference {worst:.1e}")

# 2. leave-one-person-out on the C features (honest, same idea as Day 6)
scores = []
for i, test in enumerate(train):
    Xtr, ytr = stack(train[:i] + train[i + 1:])
    m = fit_logistic(Xtr, ytr)
    F, y, use, _ = table(test)
    scores.append(balanced_accuracy(y[use], predict_proba(m, F[use]) > 0.5))
scores = np.array(scores)
print(f"2. unseen person, C features vs own baseline (20 people): mean {100*scores.mean():.1f} %  "
      f"worst {100*scores.min():.1f} %  median {100*np.median(scores):.1f} %  best {100*scores.max():.1f} %")

# 3. final model on all 20, written to the header; tested through the C code on 10 NEW people
Xall, yall = stack(train)
m = fit_logistic(Xall, yall)
header = ("/* Written by demo_day7.py. Trained on 20 SIMULATED people (Day 7). Not for real use. */\n"
          '#include "eeg_stream.h"\n'
          "static const eeg_model EEG_DEFAULT_MODEL = {\n"
          f"    {{{', '.join(f'{v:.9g}f' for v in m['mean'])}}},\n"
          f"    {{{', '.join(f'{v:.9g}f' for v in m['scale'])}}},\n"
          f"    {{{', '.join(f'{v:.9g}f' for v in m['w'])}}},\n"
          f"    {m['b']:.9g}f\n"
          "};\n")
(EMBEDDED / "eeg_model.h").write_text(header)
cmodel = make_model(m["mean"], m["scale"], m["w"], m["b"])

new = people(10, 777, 5000)
new_scores, diffs = [], []
for p in new:
    res = run_stream(p["x"], FS, cmodel)
    scored = [r for r in res if r["status"] == "scored"]
    ends = np.array([r["end_second"] for r in scored])
    y = np.where(ends <= DROWSY_FROM, 0.0, np.where(ends - 8 >= DROWSY_FROM, 1.0, np.nan))
    use = np.isfinite(y)
    pred = np.array([r["drowsy"] for r in scored])
    new_scores.append(balanced_accuracy(y[use], pred[use]))
    p["res_model"], p["ends"], p["y"] = scored, ends, y
    F, _, flag, e = table(p)
    ref = predict_proba(m, F)                           # numpy, double precision
    got = {r["end_second"]: r["prob_drowsy"] for r in scored}
    diffs.append(max(abs(got[int(k)] - ref[j]) for j, k in enumerate(e) if int(k) in got))
new_scores = np.array(new_scores)
print(f"3. exported model run in C on 10 NEW simulated people: balanced accuracy mean "
      f"{100*new_scores.mean():.1f} %  worst {100*new_scores.min():.1f} %  "
      f"median {100*np.median(new_scores):.1f} %  best {100*new_scores.max():.1f} %")
print(f"   largest difference between C and numpy probability: {max(diffs):.1e}")

# 4. blink rejection (amplitude threshold 70 uV after the 0.5 Hz high-pass)
false_rej, windows, hit, with_blink = 0, 0, 0, 0
for seed in range(20):
    _, x = synthetic_eeg(120, FS, alpha_rms=6, seed=seed)
    res = run_stream(x, FS)
    false_rej += sum(r["status"] == "rejected" for r in res)
    windows += len(res)
    blink_times = np.arange(20.0, 120, 20.0)               # a blink every 20 s (3 per minute)
    res = run_stream(add_blinks(x, FS, blink_times), FS)
    for r in res:
        touched = any(r["end_second"] - 8 <= t <= r["end_second"] for t in blink_times)
        with_blink += touched
        hit += touched and r["status"] == "rejected"
print(f"4. blink-free recordings: {false_rej} of {windows} windows wrongly rejected; "
      f"windows containing a blink (120 uV): {hit} of {with_blink} rejected")

# 5. size
print(f"5. state in RAM: {state_size()} bytes; model: {4*(3*3+1)} bytes")
if COMPILER:
    obj = EMBEDDED / "_size_check.o"
    subprocess.run([COMPILER, "-std=c99", "-Os", "-c", str(EMBEDDED / "eeg_stream.c"), "-o", str(obj)],
                   check=True)
    print("   code size on this PC (x86-64, -Os, not a microcontroller):",
          subprocess.run(["size", str(obj)], capture_output=True, text=True).stdout.split("\n")[1].split()[0],
          "bytes")
    obj.unlink()

# figure
fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.6, 1]})
order = np.argsort(new_scores)
for k, c in zip([order[0], order[len(order) // 2], order[-1]], ["#d95f02", "#1f77b4", "#2a9d5c"]):
    p = new[k]
    axes[0].plot(p["ends"], [r["prob_drowsy"] for r in p["res_model"]], color=c, lw=1.2,
                 label=f"person {k}: {100*new_scores[k]:.0f} %")
axes[0].axvline(DROWSY_FROM, color="#888888", ls="--", lw=1)
axes[0].axhline(0.5, color="#cccccc", lw=1)
axes[0].text(DROWSY_FROM + 3, 0.04, "drowsy from here (simulated)", fontsize=8, color="#555555")
axes[0].set_xlabel("time (s)"); axes[0].set_ylabel("C output: probability drowsy")
axes[0].set_title("Held-out simulated people, worst / median / best", fontsize=10)
axes[0].legend(frameon=False, fontsize=8, loc="center left")
for k, (name, s) in enumerate([("leave-one-out\n(20 people)", scores), ("10 new people\nthrough C", new_scores)]):
    axes[1].scatter(np.full(len(s), k) + np.random.default_rng(k).uniform(-.12, .12, len(s)),
                    100 * s, s=26, color="#1f77b4", alpha=.8, zorder=3)
    axes[1].hlines(100 * s.mean(), k - .3, k + .3, color="black", lw=2, zorder=4)
axes[1].axhline(50, color="#aaaaaa", ls="--", lw=1)
axes[1].set_xticks([0, 1], ["leave-one-out\n(20 people)", "10 new people\nthrough C"])
axes[1].set_ylim(40, 102); axes[1].set_ylabel("balanced accuracy (%)")
axes[1].set_title("Synthetic data; bar = mean", fontsize=10)
for ax in axes:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "figures" / "day7_embedded.png", dpi=150)
