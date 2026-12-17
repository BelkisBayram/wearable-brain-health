"""Day 3: how far do we get without a neural network, and even without the image?

Needs the cache written by day02_preprocess.py, which leaves out the locked test set.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke import settings, simple_features
from stroke.evaluate import scores_with_interval
from stroke.hu import SIZE
from stroke.splits import TEST

CACHE = BASE / "data/cache"


def out_of_fold(x, index):
    """Every slice is scored by a forest that never saw its scan. Fixed settings, no tuning."""
    x, p = np.asarray(x, float), np.zeros(len(index))
    for k in sorted(index.fold.unique()):
        train, held_out = index.fold != k, index.fold == k
        forest = RandomForestClassifier(500, min_samples_leaf=5, class_weight="balanced",
                                        n_jobs=-1, random_state=0)
        p[held_out] = forest.fit(x[train], index.stroke[train]).predict_proba(x[held_out])[:, 1]
    return p.round(4)


def shuffled_label_check(x, index, repeats=3):
    """Give every scan the label of a random other scan: an honest pipeline must drop to about 0.5."""
    by_scan, out = index.groupby("scan").stroke.first(), []
    for seed in range(repeats):
        mixed = pd.Series(np.random.default_rng(seed).permutation(by_scan), by_scan.index)
        fake = index.assign(stroke=index.scan.map(mixed))
        out.append(round(float(roc_auc_score(fake.stroke, out_of_fold(x, fake))), 4))
    return out


def stroke_share(index, key, at_least=1):
    """How many slices and scan groups each setting has, and how often they show a stroke."""
    return {str(v): {"slices": len(t), "scan_groups": int(t.scan.nunique()),
                     "stroke_share": round(float(t.stroke.mean()), 4)}
            for v, t in index.groupby(key) if len(t) >= at_least}


def image_features(index, table):
    mm = table.pixel_spacing * table[["rows", "columns"]].max(axis=1) / SIZE
    hu = np.load(CACHE / "hu.npy")
    with ProcessPoolExecutor() as pool:
        return pd.DataFrame(pool.map(simple_features.simple_features, hu, mm, chunksize=32))


def draw(report, path):
    colours = {"Ischemia": "#d98032", "Bleeding": "#b23a48"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    names = list(report["models"])
    for shift, (kind, colour) in zip((0.14, -0.14), colours.items()):
        v = np.array([report["models"][m][f"auc_{kind.lower()}"] for m in names])
        y = np.arange(len(names))[::-1] + shift
        a.errorbar(v[:, 0], y, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=colour,
                   capsize=3, label=kind)
        for value, high, yy in zip(v[:, 0], v[:, 2], y):
            a.text(high + 0.012, yy, f"{value:.2f}", va="center", fontsize=9)
    a.set_yticks(np.arange(len(names))[::-1], names)
    a.set(xlim=(0.45, 1.05), ylim=(-0.5, len(names) - 0.1), xlabel="AUC (95% interval)",
          title="Scanner settings alone beat guessing")
    a.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    single = pd.Series(report["auc_of_one_group_alone"]["settings"]).sort_values()
    b.barh(single.index, single.values - 0.5, left=0.5, color="#5b7a99", height=0.55)
    for y, value in enumerate(single):
        b.text(value + 0.01, y, f"{value:.2f}", va="center", fontsize=9)
    b.set(xlim=(0.45, 1.05), xlabel="AUC using only this setting", title="Which setting gives it away?")
    for ax in (a, b):
        ax.set_xticks(np.arange(5, 11) / 10)
        ax.axvline(0.5, color="#444444", lw=1, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def main():
    index = pd.read_csv(CACHE / "index.csv")
    assert not (index.fold == TEST).any()
    table = settings.settings_table(index)
    x_settings, x_image = settings.one_hot(table), image_features(index, table)

    models = {"Scanner settings only": x_settings, "Simple image features": x_image,
              "Both together": pd.concat([x_settings, x_image], axis=1)}
    saved, report = [], {"slices": len(index), "scan_groups": int(index.scan.nunique()),
                         "locked_test_slices_used": int((index.fold == TEST).sum()), "models": {}}
    for name, x in models.items():
        p = index[["image", "label", "scan", "fold"]].assign(
            probability=out_of_fold(x, index), model=name, edit="none")
        saved.append(p)
        report["models"][name] = scores_with_interval(p)
        report["models"][name]["auc_per_fold"] = [
            round(float(roc_auc_score(f.label != "Normal", f.probability)), 4) for _, f in p.groupby("fold")]
    pd.concat(saved).to_csv(BASE / "results/day03_predictions.csv", index=False, lineterminator="\n")

    def auc_alone(x):
        return round(float(roc_auc_score(index.stroke, out_of_fold(x, index))), 4)

    report["auc_of_one_group_alone"] = {
        "settings": {g: auc_alone(settings.one_hot(table[c])) for g, c in settings.GROUPS.items()},
        "image": {g: auc_alone(x_image.filter(regex=f"^{p}"))
                  for g, p in simple_features.GROUPS.items()}}
    report["settings_auc_with_shuffled_labels"] = shuffled_label_check(x_settings, index)
    window = table.window_level.map("{:g}".format) + "/" + table.window_width.map("{:g}".format)
    report["stroke_share"] = {
        "by_brand": stroke_share(index, table.brand),
        "by_window_level_and_width": stroke_share(index, window, at_least=100),
        "by_slice_thickness_mm": stroke_share(index, table.slice_thickness.round(2), at_least=100)}
    (BASE / "results/day03_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    draw(report, BASE / "figures/day03_baselines.png")


if __name__ == "__main__":
    main()
