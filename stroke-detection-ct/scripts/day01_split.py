"""Day 1: audit the data and write the scan-level split."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke.data import CLASSES, build_index, read_header, read_png
from stroke.scans import merge_twins, scan_groups, scan_key, similarity, thumbnail
from stroke.splits import assign_folds

index = build_index()
keys, times, thumbs = [], [], []
for row in index.itertuples():
    tags = read_header(row.label, row.image)
    settings = "|".join(str(getattr(tags, k, "")) for k in (
        "SliceThickness", "Rows", "Columns", "RescaleIntercept", "WindowCenter"))
    key, time = scan_key(str(tags.file_meta.MediaStorageSOPInstanceUID),
                         str([round(float(v), 5) for v in tags.PixelSpacing]), settings)
    keys.append(key)
    times.append(time)
    thumbs.append(thumbnail(read_png(row.label, row.image)))

raw = scan_groups(keys, times)
sim = similarity(thumbs)
i, j = np.where(np.triu(sim > 0.95, k=1))
index["scan"] = merge_twins(raw, sim)
index["fold"] = assign_folds(index.label, index.scan)
index.to_csv(BASE / "splits/split_v2.csv", index=False, lineterminator="\n")


def share_of_slices_in_broken_scans(fold):
    n = pd.Series(fold).groupby(index.scan).nunique()
    return round(float(index.scan.map(n).gt(1).mean()), 4)


sizes = index.scan.value_counts()
random_fold = np.random.default_rng(0).integers(0, 5, len(index))
report = {
    "slices": len(index), "per_class": index.label.value_counts().to_dict(),
    "scan_groups": len(sizes), "median_slices_per_group": float(sizes.median()),
    "largest_group": int(sizes.max()),
    "groups_with_more_than_one_class": int((index.groupby("scan").label.nunique() > 1).sum()),
    "look_alike_pairs_over_0.95": len(i),
    "look_alike_pairs_already_in_same_group": round(float((raw[i] == raw[j]).mean()), 4),
    "slices_in_scans_broken_by_random_split": share_of_slices_in_broken_scans(random_fold),
    "slices_in_scans_broken_by_our_split": share_of_slices_in_broken_scans(index.fold.to_numpy()),
    "fold_table": {str(f): g.label.value_counts().to_dict() for f, g in index.groupby("fold")},
}
(BASE / "results/day01_split.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

colors = ["#5b7a99", "#d98032", "#b23a48"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
folds, bottom = [*range(5), -1], np.zeros(6)
for name, color in zip(CLASSES, colors):
    n = np.array([((index.fold == f) & (index.label == name)).sum() for f in folds])
    a.bar(range(6), n, bottom=bottom, color=color, label=name)
    bottom += n
a.set_xticks(range(6), [f"Fold {f}" for f in range(5)] + ["Test"])
a.set_ylim(0, bottom.max() * 1.25)
a.set(ylabel="CT slices", title="Classes are balanced across folds")
a.legend(frameon=False, ncol=3, loc="upper center")
values = [100 * report["slices_in_scans_broken_by_random_split"],
          100 * report["slices_in_scans_broken_by_our_split"]]
bars = b.bar(["Random split", "Scan-level split"], values, color=["#b23a48", "#5b7a99"], width=0.5)
b.bar_label(bars, fmt="%.0f%%", padding=3)
b.set_ylim(0, 115)
b.set(ylabel="% of slices", title="Slices whose scan is spread over several folds")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(BASE / "figures/day01_split.png", dpi=150)
