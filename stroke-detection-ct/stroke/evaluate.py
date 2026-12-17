"""Scores used on every day of the project, with confidence intervals by scan group."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TYPES = ("Ischemia", "Bleeding")
SPECIFICITY = 0.95


def thresholds_from_other_folds(probability, stroke, fold, specificity=SPECIFICITY):
    """One threshold per slice, chosen only from normal slices of the OTHER folds.

    A slice counts as "stroke" if its probability is above the threshold.
    """
    probability, stroke, fold = map(np.asarray, (probability, stroke, fold))
    out = np.empty(len(probability))
    for k in np.unique(fold):
        out[fold == k] = np.quantile(probability[(fold != k) & (stroke == 0)], specificity)
    return out


def scores(label, probability, alarm, weight=None):
    """AUC and sensitivity per stroke type (always against the normal slices), and specificity."""
    label, probability, alarm = map(np.asarray, (label, probability, alarm))
    weight = np.ones(len(label)) if weight is None else np.asarray(weight, float)
    normal = label == "Normal"
    out = {"auc": roc_auc_score(~normal, probability, sample_weight=weight)}
    for name in TYPES:
        ill = label == name
        keep = normal | ill
        out[f"auc_{name.lower()}"] = roc_auc_score(ill[keep], probability[keep], sample_weight=weight[keep])
        out[f"sensitivity_{name.lower()}"] = np.average(alarm[ill], weights=weight[ill])
    out["specificity"] = np.average(~alarm[normal], weights=weight[normal])
    return out


def scores_with_interval(table, repeats=2000, seed=0):
    """table: columns label, scan, fold, probability (out of fold). Returns {score: [value, low, high]}.

    95% bootstrap interval: whole scan groups are drawn with replacement, because slices of one
    scan are not independent. Models and thresholds stay fixed.
    """
    alarm = (table.probability > thresholds_from_other_folds(
        table.probability, table.label != "Normal", table.fold)).to_numpy()
    codes, groups = pd.factorize(table.scan)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        times_drawn = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
        draws.append(scores(table.label, table.probability, alarm, times_drawn[codes]))
    low, high = pd.DataFrame(draws).quantile([0.025, 0.975]).to_numpy()
    point = scores(table.label, table.probability, alarm)
    return {k: [round(float(v), 4) for v in (point[k], low[i], high[i])] for i, k in enumerate(point)}
