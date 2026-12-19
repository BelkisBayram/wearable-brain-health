"""Day 5: the Day 4 network on all five folds, with confidence intervals.

For each fold k: train on the other four folds (minus 1/8 of their scan groups, kept aside to choose
the alarm threshold), then score fold k. Same settings as Day 4. The locked test set is not in the
cache and is never touched. Needs the cache written by day02_preprocess.py.

    python scripts/day05_crossval.py              # train missing folds, then report
    python scripts/day05_crossval.py --report-only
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
from stroke.settings import auc_within_window
from stroke.splits import TEST, threshold_scans

CACHE = BASE / "data/cache"
WORK = BASE / "data/day05"
FOLDS, SIZE, EPOCHS, SEED = range(5), 192, 5, 0
MODEL = "ResNet-18 (ImageNet start)"
COLUMNS = ["image", "label", "scan", "fold"]


def masks(index, fold):
    scored = (index.fold == fold).to_numpy()
    held = threshold_scans(index, ~scored, seed=SEED)
    train = ~scored & ~held
    assert not set(index.scan[train]) & (set(index.scan[held]) | set(index.scan[scored]))
    return scored, held, train


def fit_fold(index, x, fold):
    """Train one model without `fold`; save its predictions (scored fold + threshold scans)."""
    scored, held, train = masks(index, fold)
    model = cnn.build_model(cnn.download_weights(BASE / "data/weights"))
    y_held = index.stroke.to_numpy()[held]
    start = time.time()
    with open(WORK / "train.log", "a") as log:
        history = cnn.train(
            model, x[train], index.stroke.to_numpy()[train], EPOCHS, seed=SEED,
            after_epoch=lambda m: {"threshold_scans_auc": round(float(roc_auc_score(y_held, cnn.predict(m, x[held]))), 4)},
            log=lambda info: print(json.dumps({"fold": fold, **info}), file=log, flush=True))
    out = pd.concat([
        index[scored][COLUMNS].assign(probability=cnn.predict(model, x[scored]), role="scored"),
        index[held][COLUMNS].assign(probability=cnn.predict(model, x[held]), role="threshold")])
    out = out.assign(probability=out.probability.round(4), model_without_fold=fold, model=MODEL, edit="none")
    info = {"fold": fold, "training_slices": int(train.sum()), "training_scan_groups": int(index.scan[train].nunique()),
            "threshold_slices": int(held.sum()), "threshold_scan_groups": int(index.scan[held].nunique()),
            "scored_slices": int(scored.sum()), "scored_scan_groups": int(index.scan[scored].nunique()),
            "training_minutes": round((time.time() - start) / 60, 1), "history": history}
    out.to_csv(WORK / f"fold{fold}.csv", index=False, lineterminator="\n")
    (WORK / f"fold{fold}.json").write_text(json.dumps(info, indent=2))


def own_thresholds(predictions):
    """Per model: the 95% quantile of its scores on the normal slices of its own threshold scans."""
    ref = predictions[(predictions.role == "threshold") & (predictions.label == "Normal")]
    return ref.groupby("model_without_fold").probability.quantile(SPECIFICITY)


SHORT = {MODEL: "ResNet-18", "Both together": "Forest: settings + features",
         "Simple image features": "Forest: image features", "Scanner settings only": "Forest: settings only"}
COLOURS = {MODEL: "#1f4e79", "Both together": "#8c8c8c", "Simple image features": "#c4a35a",
           "Scanner settings only": "#b23a48"}


def draw(per_fold, pooled, path):
    """Pooled AUC with its 95% interval (left mark) and one dot per fold (right), per stroke type."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True, sharey=True)
    names = list(COLOURS)
    for ax, kind in zip(axes, TYPES):
        key = f"auc_{kind.lower()}"
        for i, name in enumerate(names):
            point, low, high = pooled[name][key]
            ax.errorbar(i - 0.12, point, yerr=[[point - low], [high - point]], fmt="s", ms=7,
                        color=COLOURS[name], capsize=4, lw=1.6)
            ax.text(i - 0.2, point, f"{point:.2f}", ha="right", va="center", fontsize=9)
            values = [per_fold[name][k][key] for k in sorted(per_fold[name])]
            ax.scatter(np.full(len(values), i + 0.15), values, color=COLOURS[name], s=18,
                       alpha=0.7, zorder=3)
        ax.set_xticks(range(len(names)), [SHORT[n].replace(": ", ":\n") for n in names], fontsize=8.5)
        ax.set(xlim=(-0.7, len(names) - 0.5), ylim=(0.75, 1.0), title=f"{kind} vs. normal, 5 folds")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUC (square: all folds, 95% interval; dots: single folds)")
    fig.savefig(path, dpi=150)


def report(index):
    predictions = pd.concat([pd.read_csv(WORK / f"fold{k}.csv") for k in FOLDS], ignore_index=True)
    predictions.to_csv(BASE / "results/day05_predictions.csv", index=False, lineterminator="\n")
    training = [json.loads((WORK / f"fold{k}.json").read_text()) for k in FOLDS]
    threshold = own_thresholds(predictions)
    cnn_table = predictions[predictions.role == "scored"].sort_values("image").reset_index(drop=True)
    alarm_at = cnn_table.model_without_fold.map(threshold).to_numpy()

    forests = pd.read_csv(BASE / "results/day03_predictions.csv")
    p = {MODEL: cnn_table.set_index("image").probability}
    alarms = {MODEL: alarm_at}
    for name, t in forests.groupby("model", sort=False):
        p[name] = t.set_index("image").probability
    p = pd.DataFrame(p).loc[cnn_table.image]
    assert not p.isna().any().any()
    labels, scans, folds = cnn_table.label.to_numpy(), cnn_table.scan.to_numpy(), cnn_table.fold.to_numpy()

    pooled, per_fold, exact = {}, {}, {}
    for name in p.columns:
        table = cnn_table[COLUMNS].assign(probability=p[name].to_numpy())
        # Forests: Day 3 rule (threshold from the normal slices of the other folds).
        pooled[name] = scores_with_interval(table, threshold=alarms.get(name))
        per_fold[name] = per_fold_scores(table, threshold=alarms.get(name))
        exact[name] = sensitivity_at_specificity_with_interval(table)

    out = {"folds": len(FOLDS), "image_size": SIZE, "epochs": EPOCHS, "seed": SEED, "batch": 32,
           "learning_rate": 3e-4, "scored_slices": len(cnn_table), "scored_scan_groups": int(cnn_table.scan.nunique()),
           "locked_test_slices_used": 0,
           "training_minutes": [t["training_minutes"] for t in training],
           "thresholds": {str(k): round(float(v), 4) for k, v in threshold.items()},
           "pooled_out_of_fold": pooled, "per_fold": per_fold,
           "per_fold_mean_sd": {name: {key: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)]
                                       for key, v in pd.DataFrame(per_fold[name]).T.items()}
                                for name in p.columns},
           "sensitivity_at_95_specificity_within_each_fold": exact,
           "cnn_minus_forest": {name: paired_auc_difference(labels, p[MODEL], p[name], scans)
                                for name in p.columns[1:]},
           "auc_within_one_display_window": auc_within_window(
               index.set_index("image").loc[cnn_table.image].reset_index(), {k: p[k].to_numpy() for k in p.columns}),
           "training": training}
    day04 = pd.read_csv(BASE / "results/day04_predictions.csv").query("role == 'scored'").set_index("image")
    fold0 = cnn_table[folds == 0].set_index("image")
    out["fold0_repeat_of_day4"] = {
        "auc_day4": round(float(roc_auc_score(day04.label != "Normal", day04.probability)), 4),
        "auc_day5": round(float(roc_auc_score(fold0.label != "Normal", fold0.probability)), 4),
        "probability_correlation": round(float(np.corrcoef(fold0.probability, day04.probability.loc[fold0.index])[0, 1]), 4)}
    (BASE / "results/day05_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("training", "per_fold")}, indent=1))
    draw(per_fold, pooled, BASE / "figures/day05_crossval.png")


def main():
    torch.set_num_threads(2)
    index = pd.read_csv(CACHE / "index.csv")
    assert not (index.fold == TEST).any()
    WORK.mkdir(parents=True, exist_ok=True)
    if "--report-only" not in sys.argv:
        x = None
        for fold in FOLDS:
            if (WORK / f"fold{fold}.csv").exists():
                continue
            if x is None:
                x = cnn.shrink(np.load(CACHE / "hu.npy", mmap_mode="r"), SIZE)
            fit_fold(index, x, fold)
    report(index)


if __name__ == "__main__":
    main()
