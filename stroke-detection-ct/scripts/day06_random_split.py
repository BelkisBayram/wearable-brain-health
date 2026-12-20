"""Day 6: how much does a slice-level random split inflate the score?

The Day 5 recipe (ResNet-18, 192 px, 5 epochs, seed 0) is trained again on the same 5,699
development slices, but the five folds are now drawn slice by slice, ignoring scans: the common
mistake. Every slice then has two out-of-fold scores, one from each split, and the two are compared
on the same slices. The locked test set is not in the cache and is never touched.

    python scripts/day06_random_split.py              # train missing folds, then report
    python scripts/day06_random_split.py --report-only
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke import cnn
from stroke.evaluate import (SPECIFICITY, TYPES, paired_auc_difference, per_fold_scores,
                             scores_with_interval, sensitivity_at_specificity_with_interval)
from stroke.splits import TEST, random_slice_folds, seen_scan_share, threshold_scans

CACHE = BASE / "data/cache"
WORK = BASE / "data/day06"
FOLDS, SIZE, EPOCHS, SEED = range(5), 192, 5, 0
MODEL = "ResNet-18, random slice split"
COLUMNS = ["image", "label", "scan", "fold", "random_fold"]


def masks(index, fold):
    """Like Day 5, but folds and threshold slices are drawn per slice, not per scan."""
    scored = (index.random_fold == fold).to_numpy()
    held = threshold_scans(index, ~scored, seed=SEED, by="image")
    return scored, held, ~scored & ~held


def fit_fold(index, x, fold):
    scored, held, train = masks(index, fold)
    model = cnn.build_model(cnn.download_weights(BASE / "data/weights"))
    y_held = index.stroke.to_numpy()[held]
    start = time.time()
    with open(WORK / "train.log", "a") as log:
        history = cnn.train(
            model, x[train], index.stroke.to_numpy()[train], EPOCHS, seed=SEED,
            after_epoch=lambda m: {"threshold_slices_auc": round(float(roc_auc_score(y_held, cnn.predict(m, x[held]))), 4)},
            log=lambda info: print(json.dumps({"fold": fold, **info}), file=log, flush=True))
    out = pd.concat([
        index[scored][COLUMNS].assign(probability=cnn.predict(model, x[scored]), role="scored"),
        index[held][COLUMNS].assign(probability=cnn.predict(model, x[held]), role="threshold")])
    out = out.assign(probability=out.probability.round(4), model_without_fold=fold, model=MODEL, edit="none")
    info = {"fold": fold, "training_slices": int(train.sum()), "threshold_slices": int(held.sum()),
            "scored_slices": int(scored.sum()),
            "scored_slices_whose_scan_was_in_training": round(float(np.isin(index.scan[scored], index.scan[train]).mean()), 4),
            "training_minutes": round((time.time() - start) / 60, 1), "history": history}
    out.to_csv(WORK / f"fold{fold}.csv", index=False, lineterminator="\n")
    (WORK / f"fold{fold}.json").write_text(json.dumps(info, indent=2))


def own_threshold_per_slice(predictions, scored):
    """Each model's threshold: the 95% quantile of its normal threshold slices' scores."""
    ref = predictions[(predictions.role == "threshold") & (predictions.label == "Normal")]
    return scored.model_without_fold.map(ref.groupby("model_without_fold").probability.quantile(SPECIFICITY)).to_numpy()


def compare(random_table, scan_table, random_threshold, scan_threshold):
    """Both splits scored on the same slices (same row order); thresholds are per slice."""
    out = {}
    for name, table, threshold in (("random_slice_split", random_table, random_threshold),
                                   ("scan_level_split", scan_table, scan_threshold)):
        out[name] = {
            "pooled_with_own_thresholds": scores_with_interval(table, threshold=threshold),
            "sensitivity_at_95_specificity_within_each_fold": sensitivity_at_specificity_with_interval(table),
            "per_fold": per_fold_scores(table, threshold=threshold),
            "slices_whose_scan_was_in_training": round(seen_scan_share(table.scan, table.fold), 4)}
    out["random_minus_scan_level_auc"] = paired_auc_difference(
        random_table.label, random_table.probability, scan_table.probability, random_table.scan)
    return out


COLOURS = {"random_slice_split": "#b23a48", "scan_level_split": "#1f4e79"}
LABELS = {"random_slice_split": "Random slice split (leaky)", "scan_level_split": "Scan-level split (Day 5)"}


def draw(result, path):
    """AUC (left) and sensitivity at 95% specificity (right), per stroke type, both splits."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    panels = (("pooled_with_own_thresholds", "auc_{}", "AUC", (0.85, 1.0)),
              ("sensitivity_at_95_specificity_within_each_fold", "sensitivity_{}",
               "Sensitivity at 95% specificity", (0.5, 1.0)))
    for ax, (block, key, title, ylim) in zip(axes, panels):
        for j, split in enumerate(COLOURS):
            for i, kind in enumerate(TYPES):
                point, low, high = result[split][block][key.format(kind.lower())]
                x = i + (j - 0.5) * 0.3
                ax.errorbar(x, point, yerr=[[point - low], [high - point]], fmt="s", ms=7, capsize=4,
                            lw=1.6, color=COLOURS[split], label=LABELS[split] if i == 0 else None)
                ax.text(x + 0.05, point, f"{point:.2f}", ha="left", va="center", fontsize=9)
        ax.set_xticks(range(len(TYPES)), [f"{k} vs. normal" for k in TYPES])
        ax.set(xlim=(-0.5, len(TYPES) - 0.4), ylim=ylim, title=title)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Same slices, same network: only the split differs (5 folds, 95% intervals by scan)",
                 fontsize=10.5)
    fig.savefig(path, dpi=150)


def report():
    predictions = pd.concat([pd.read_csv(WORK / f"fold{k}.csv") for k in FOLDS], ignore_index=True)
    predictions.to_csv(BASE / "results/day06_predictions.csv", index=False, lineterminator="\n")
    training = [json.loads((WORK / f"fold{k}.json").read_text()) for k in FOLDS]

    scored = predictions[predictions.role == "scored"].sort_values("image").reset_index(drop=True)
    random_threshold = own_threshold_per_slice(predictions, scored)
    random_table = scored.assign(fold=scored.random_fold)[["image", "label", "scan", "fold", "probability"]]

    day05 = pd.read_csv(BASE / "results/day05_predictions.csv")
    old = day05[day05.role == "scored"].sort_values("image").reset_index(drop=True)
    assert (old.image.to_numpy() == scored.image.to_numpy()).all()
    scan_threshold = own_threshold_per_slice(day05, old)

    out = {"folds": len(FOLDS), "image_size": SIZE, "epochs": EPOCHS, "seed": SEED,
           "scored_slices": len(scored), "scored_scan_groups": int(scored.scan.nunique()),
           "locked_test_slices_used": 0,
           "training_minutes": [t["training_minutes"] for t in training],
           **compare(random_table, old[["image", "label", "scan", "fold", "probability"]],
                     random_threshold, scan_threshold),
           "probability_correlation_between_splits": round(float(np.corrcoef(scored.probability, old.probability)[0, 1]), 4),
           "training": training}
    (BASE / "results/day06_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "training"}, indent=1))
    draw(out, BASE / "figures/day06_random_vs_scan.png")


def main():
    torch.set_num_threads(2)
    index = pd.read_csv(CACHE / "index.csv")
    assert not (index.fold == TEST).any()
    index["random_fold"] = random_slice_folds(index.label, seed=SEED)
    WORK.mkdir(parents=True, exist_ok=True)
    if "--report-only" not in sys.argv:
        x = None
        for fold in FOLDS:
            if (WORK / f"fold{fold}.csv").exists():
                continue
            if x is None:
                x = cnn.shrink(np.load(CACHE / "hu.npy", mmap_mode="r"), SIZE)
            fit_fold(index, x, fold)
    report()


if __name__ == "__main__":
    main()
