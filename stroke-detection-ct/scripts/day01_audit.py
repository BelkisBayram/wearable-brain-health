"""Day 1: audit the data and write the leakage-aware split."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke.data import CLASSES, DEFAULT_ROOT, build_index, read_gray
from stroke.grouping import STANDARD_SHAPE, head_thumbnail, make_groups, similarity, thumbnail
from stroke.splits import assign_folds

index = build_index()
thumbs, heads, shapes, hashes = [], [], [], []
for file in index.file:
    image = read_gray(DEFAULT_ROOT / file)
    thumbs.append(thumbnail(image))
    heads.append(head_thumbnail(image))
    shapes.append(image.shape)
    hashes.append(hashlib.md5(image.tobytes() + str(image.shape).encode()).hexdigest())

index["hash"] = hashes
by_hash = index.groupby("hash").label.agg(["size", "nunique"])
conflicting = index.hash.isin(by_hash.index[by_hash["nunique"] > 1])
excluded = index.file[conflicting].tolist()

index["group"] = make_groups(thumbs, heads, shapes)
keep = ~conflicting.to_numpy()
index.loc[keep, "fold"] = assign_folds(index.label[keep], index.group[keep])
split = index[keep].astype({"fold": int})
split[["file", "label", "stroke", "group", "fold"]].to_csv(
    BASE / "splits/split_v1.csv", index=False, lineterminator="\n")

sim = np.maximum(similarity(thumbs), similarity(heads))
np.fill_diagonal(sim, -1)
nearest = sim.max(axis=1)
# What an ordinary random split would do: share of validation slices with a twin in training.
rng = np.random.default_rng(42)
random_fold = rng.integers(0, 5, len(index))
leaks = [(sim[i, random_fold != random_fold[i]] > 0.95).any() for i in range(len(index))]
sizes = split.group.value_counts()
kept = np.flatnonzero(keep)
folds_kept = split.fold.to_numpy()
crossing = (sim[np.ix_(kept, kept)] > 0.95) & (folds_kept[:, None] != folds_kept[None])
report = {
    "images": len(index),
    "per_class": index.label.value_counts().to_dict(),
    "exact_duplicate_sets": int((by_hash["size"] > 1).sum()),
    "excluded_conflicting_labels": excluded,
    "non_standard_size_images": int(sum(s != STANDARD_SHAPE for s in shapes)),
    "images_with_near_twin_over_0.95": int((nearest > 0.95).sum()),
    "random_split_leak_share": round(float(np.mean(leaks)), 4),
    "twin_pairs_crossing_our_split": int(crossing.sum() // 2),
    "groups": int(len(sizes)), "largest_group": int(sizes.max()),
    "fold_table": {str(f): g.label.value_counts().to_dict() for f, g in split.groupby("fold")},
}
(BASE / "results/day01_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

names, colors = list(CLASSES), ["#5b7a99", "#d98032", "#b23a48"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
folds = [*range(5), -1]
bottom = np.zeros(len(folds))
for name, color in zip(names, colors):
    n = np.array([((split.fold == f) & (split.label == name)).sum() for f in folds])
    a.bar(range(len(folds)), n, bottom=bottom, color=color, label=name)
    bottom += n
a.set_xticks(range(len(folds)), [f"Fold {f}" for f in range(5)] + ["Test"])
a.set_ylim(0, bottom.max() * 1.25)
a.set(ylabel="CT slices", title="Classes are balanced across folds")
a.legend(frameon=False, ncol=3, loc="upper center")
b.hist(nearest, bins=60, color="#5b7a99")
b.set_ylim(0, b.get_ylim()[1] * 1.25)
b.axvline(0.95, color="#b23a48", ls="--")
b.text(0.947, b.get_ylim()[1] * 0.98, "grouping\nthreshold", ha="right", va="top", color="#b23a48")
b.set(xlabel="Correlation with the most similar other slice", ylabel="CT slices",
      title="Many slices have a near twin")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(BASE / "figures/day01_audit.png", dpi=150)
