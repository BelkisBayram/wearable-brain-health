"""Day 6: alert vs drowsy classifier, tested on windows (leaky) and on unseen people (honest).

ALL DATA IS SYNTHETIC. 20 simulated people, each with their own EEG sizes and their own amount of
change when drowsy. Every range below is my own assumption, not measured from people.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eeg.classify import (baseline_normalize, leave_one_person_out, person_windows,
                          random_window_cv)
from eeg.synthetic import synthetic_state_eeg

FS, N_PEOPLE, DROWSY_FROM, TOTAL, BASE_S = 250, 20, 240.0, 360.0, 120.0


def make_people(seed=0):
    rng = np.random.default_rng(seed)
    people = []
    for i in range(N_PEOPLE):
        theta, alpha, beta = rng.uniform(1.5, 3), rng.uniform(1.5, 6), rng.uniform(3, 6)
        g_theta, g_alpha, g_beta = rng.uniform(1.2, 3.5), rng.uniform(0.5, 1.3), rng.uniform(0.4, 0.9)
        bg = rng.uniform(6, 10)
        knot = lambda a, g: [(0, a), (DROWSY_FROM, a), (DROWSY_FROM + 0.01, a * g), (TOTAL, a * g)]
        _, x = synthetic_state_eeg(TOTAL, FS, knot(theta, g_theta), knot(alpha, g_alpha),
                                   knot(beta, g_beta), background_rms=bg, seed=1000 + i)
        F, y, base = person_windows(x, FS, DROWSY_FROM, BASE_S)
        people.append({"F": F, "y": y, "base": base, "g_theta": g_theta, "alpha": alpha})
    return people


people = make_people()
raw = people
norm = [dict(p, F=baseline_normalize(p["F"], int(p["base"].sum()))) for p in people]

res = {
    "random windows, raw features (leaky)": random_window_cv(raw),
    "unseen person, raw features": leave_one_person_out(raw),
    "unseen person, vs own baseline": leave_one_person_out(norm),
    "unseen person, vs own baseline, theta/alpha only": leave_one_person_out(norm, columns=[0]),
}
print("Day 6, SYNTHETIC: 20 simulated people x 360 s (alert to 240 s, drowsy after), "
      "balanced accuracy (50 % = chance)")
for name, s in res.items():
    print(f"  {name:50s} mean {100*s.mean():5.1f} %  min {100*s.min():5.1f} %  "
          f"median {100*np.median(s):5.1f} %  max {100*s.max():5.1f} %  (n={len(s)})")

best = res["unseen person, vs own baseline"]
g = np.array([p["g_theta"] for p in people])
print(f"  correlation of per-person accuracy with that person's theta growth (baseline model): "
      f"{np.corrcoef(g, best)[0, 1]:.2f}")
worst = np.argsort(best)[:3]
for i in worst:
    print(f"  person {i:2d}: accuracy {100*best[i]:5.1f} %, theta x{people[i]['g_theta']:.2f}, "
          f"alert alpha {people[i]['alpha']:.1f} uV")

fig, ax = plt.subplots(figsize=(8, 4.2))
names = list(res)[:3]
cols = ["#7f7f7f", "#1f77b4", "#d95f02"]
for k, (name, c) in enumerate(zip(names, cols)):
    s = 100 * res[name]
    ax.scatter(np.full(len(s), k) + np.random.default_rng(k).uniform(-.12, .12, len(s)), s,
               color=c, s=28, alpha=.8, zorder=3)
    ax.hlines(s.mean(), k - .3, k + .3, color="black", lw=2, zorder=4)
ax.axhline(50, color="#aaaaaa", lw=1, ls="--")
ax.text(2.45, 51, "chance", color="#666666", ha="right", fontsize=9)
ax.set_xticks(range(3), ["random windows\n(leaky, 5 folds)", "unseen person\nraw features",
                          "unseen person\nvs own baseline"])
ax.set_ylabel("balanced accuracy (%)")
ax.set_ylim(40, 102)
ax.set_title("Synthetic data: the mean hides people the model fails on\n"
             "dots = folds or people, black bar = mean", fontsize=10)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("figures/day6_classifier.png", dpi=150)
