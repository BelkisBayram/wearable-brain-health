"""Day 4: a CNN baseline (ImageNet ResNet-18) on one fold, compared with the Day 3 forests.

Training: folds 1-4, minus a few scan groups kept aside to choose the alarm threshold.
Scoring: fold 0. The locked test set is not in the cache and is never touched.
Needs the cache written by day02_preprocess.py.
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
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke import cnn, settings
from stroke.evaluate import (SPECIFICITY, TYPES, paired_auc_difference, scores_with_interval,
                             sensitivity_at_exact_specificity, thresholds_from_other_folds)
from stroke.splits import TEST

CACHE = BASE / "data/cache"
FOLD, SIZE, EPOCHS, SEED = 0, 192, 5, 0
MODEL = "ResNet-18 (ImageNet start)"


def threshold_scans(index, train, parts=8, seed=SEED):
    """About 1/parts of the training scan groups, stratified by class: they choose the threshold."""
    rows = np.flatnonzero(train)
    split = StratifiedGroupKFold(parts, shuffle=True, random_state=seed)
    _, held = next(split.split(rows, index.label.to_numpy()[rows], index.scan.to_numpy()[rows]))
    out = np.zeros(len(index), bool)
    out[rows[held]] = True
    return out


def auc_within_window(scored, models):
    """AUC inside groups that share one display window: here the window cannot be the clue."""
    table = settings.settings_table(scored)
    window = (table.window_level.map("{:g}".format) + "/" + table.window_width.map("{:g}".format)).to_numpy()
    out = {}
    for value in pd.Series(window).value_counts().index:
        rows = window == value
        part = scored[rows]
        if rows.sum() < 100 or part.stroke.nunique() < 2 or part.stroke.value_counts().min() < 20:
            continue
        out[value] = {"slices": int(rows.sum()), "stroke_share": round(float(part.stroke.mean()), 3)}
        out[value] |= {name: round(float(roc_auc_score(part.stroke, p[rows])), 4)
                       for name, p in models.items()}
    return out


SHORT = {MODEL: "ResNet-18", "Both together": "Forest: settings + features",
         "Simple image features": "Forest: image features",
         "Scanner settings only": "Forest: scanner settings"}


def draw(curves, path):
    colours = {MODEL: "#1f4e79", "Both together": "#8c8c8c", "Simple image features": "#c4a35a",
               "Scanner settings only": "#b23a48"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for ax, kind in zip(axes, TYPES):
        for name, colour in colours.items():
            fpr, tpr, auc = curves[kind][name]
            ax.plot(fpr, tpr, color=colour, lw=2.2 if name == MODEL else 1.4,
                    label=f"{SHORT[name]}  {auc:.2f}")
        ax.axvline(1 - SPECIFICITY, color="#444444", lw=1, ls="--")
        ax.text(1 - SPECIFICITY + 0.01, 0.03, "95% specificity", fontsize=8, color="#444444")
        ax.set(xlim=(0, 0.5), ylim=(0, 1.01), xlabel="False alarms (share of normal slices)",
               ylabel="Strokes found", title=f"{kind} vs. normal, fold {FOLD}")
        ax.legend(frameon=False, loc="lower right", fontsize=8.5, title="AUC", title_fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def fit(index, x, scored, held, train):
    """Train on `train`, then score the held-out threshold scans and the scored fold."""
    model = cnn.build_model(cnn.download_weights(BASE / "data/weights"))
    y_held = index.stroke.to_numpy()[held]
    log = open(BASE / "data/day04_train.log", "a")
    start = time.time()
    history = cnn.train(
        model, x[train], index.stroke.to_numpy()[train], EPOCHS, seed=SEED,
        after_epoch=lambda m: {"threshold_scans_auc": round(float(roc_auc_score(y_held, cnn.predict(m, x[held]))), 4)},
        log=lambda info: print(json.dumps(info), file=log, flush=True))
    (BASE / "checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), BASE / f"checkpoints/day04_fold{FOLD}.pt")
    columns = ["image", "label", "scan", "fold"]
    predictions = pd.concat([
        index[scored][columns].assign(probability=cnn.predict(model, x[scored]), role="scored"),
        index[held][columns].assign(probability=cnn.predict(model, x[held]), role="threshold")]).assign(
        probability=lambda t: t.probability.round(4), model=MODEL, edit="none")
    predictions.to_csv(BASE / "results/day04_predictions.csv", index=False, lineterminator="\n")
    return {"training_minutes": round((time.time() - start) / 60, 1), "history": history}


def report(index, scored, held, train, training):
    """Everything below reads only the saved predictions: rerun with --report-only."""
    predictions = pd.read_csv(BASE / "results/day04_predictions.csv")
    reference = predictions[predictions.role == "threshold"]
    threshold = float(np.quantile(reference.probability[reference.label == "Normal"], SPECIFICITY))
    cnn_table = predictions[predictions.role == "scored"].reset_index(drop=True)
    forests = pd.read_csv(BASE / "results/day03_predictions.csv")
    out = {"fold": FOLD, "image_size": SIZE, "epochs": EPOCHS, "seed": SEED, "batch": 32,
           "learning_rate": 3e-4, "training_slices": int(train.sum()),
           "training_scan_groups": int(index.scan[train].nunique()),
           "threshold_slices": int(held.sum()), "threshold_scan_groups": int(index.scan[held].nunique()),
           "scored_slices": int(scored.sum()), "scored_scan_groups": int(index.scan[scored].nunique()),
           "locked_test_slices_used": 0, **training, "threshold": round(threshold, 4),
           "models": {MODEL: scores_with_interval(cnn_table, threshold=threshold)}}
    p = {MODEL: cnn_table.set_index("image").probability}
    for name, t in forests.groupby("model", sort=False):
        t = t.reset_index(drop=True)
        alarm_at = thresholds_from_other_folds(t.probability, t.label != "Normal", t.fold)
        keep = (t.fold == FOLD).to_numpy()
        out["models"][name] = scores_with_interval(t[keep], threshold=alarm_at[keep])
        p[name] = t[keep].set_index("image").probability
    p = pd.DataFrame(p).loc[cnn_table.image]
    labels = cnn_table.label.to_numpy()
    out["sensitivity_with_threshold_set_on_scored_fold"] = {
        name: sensitivity_at_exact_specificity(labels, p[name]) for name in p.columns}
    out["cnn_minus_forest"] = {name: paired_auc_difference(labels, p[MODEL], p[name], cnn_table.scan)
                               for name in p.columns[1:]}
    out["auc_within_one_display_window"] = auc_within_window(
        index[scored].reset_index(drop=True), {k: p[k].to_numpy() for k in p.columns})
    (BASE / "results/day04_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    curves = {}
    for kind in TYPES:
        keep = (labels == "Normal") | (labels == kind)
        curves[kind] = {name: (*roc_curve(labels[keep] == kind, p[name][keep])[:2],
                               roc_auc_score(labels[keep] == kind, p[name][keep])) for name in p.columns}
    draw(curves, BASE / "figures/day04_cnn.png")


def main():
    torch.set_num_threads(2)
    index = pd.read_csv(CACHE / "index.csv")
    assert not (index.fold == TEST).any()
    scored = (index.fold == FOLD).to_numpy()
    held = threshold_scans(index, ~scored)
    train = ~scored & ~held
    assert not set(index.scan[train]) & (set(index.scan[held]) | set(index.scan[scored]))
    if "--report-only" in sys.argv:
        old = json.loads((BASE / "results/day04_summary.json").read_text())
        training = {k: old[k] for k in ("training_minutes", "history")}
    else:
        x = cnn.shrink(np.load(CACHE / "hu.npy", mmap_mode="r"), SIZE)
        training = fit(index, x, scored, held, train)
    report(index, scored, held, train, training)


if __name__ == "__main__":
    main()
