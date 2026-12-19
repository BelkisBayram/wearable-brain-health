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


def scores_with_interval(table, repeats=2000, seed=0, threshold=None):
    """table: columns label, scan, fold, probability (out of fold). Returns {score: [value, low, high]}.

    The alarm threshold comes from the normal slices of the other folds, unless `threshold` is
    given (for example one chosen on separate validation scans).
    95% bootstrap interval: whole scan groups are drawn with replacement, because slices of one
    scan are not independent. Models and thresholds stay fixed.
    """
    if threshold is None:
        threshold = thresholds_from_other_folds(table.probability, table.label != "Normal", table.fold)
    alarm = (table.probability > threshold).to_numpy()
    codes, groups = pd.factorize(table.scan)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        times_drawn = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
        draws.append(scores(table.label, table.probability, alarm, times_drawn[codes]))
    low, high = pd.DataFrame(draws).quantile([0.025, 0.975]).to_numpy()
    point = scores(table.label, table.probability, alarm)
    return {k: [round(float(v), 4) for v in (point[k], low[i], high[i])] for i, k in enumerate(point)}


def paired_auc_difference(label, p_a, p_b, scan, repeats=2000, seed=0):
    """AUC of model A minus AUC of model B on the same slices, per stroke type, with a 95% interval.

    Both models are scored on the same resampled scan groups, so the interval is about the gap.
    """
    label, p_a, p_b = map(np.asarray, (label, p_a, p_b))
    codes, groups = pd.factorize(np.asarray(scan))
    rng = np.random.default_rng(seed)
    out = {}
    for name in TYPES:
        keep = (label == "Normal") | (label == name)
        y, a, b, c = label[keep] == name, p_a[keep], p_b[keep], codes[keep]

        def gap(w):
            return roc_auc_score(y, a, sample_weight=w) - roc_auc_score(y, b, sample_weight=w)

        draws = [gap(np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[c])
                 for _ in range(repeats)]
        low, high = np.quantile(draws, [0.025, 0.975])
        out[f"auc_{name.lower()}"] = [round(float(v), 4) for v in (gap(None), low, high)]
    return out


def sensitivity_at_exact_specificity(label, probability, specificity=SPECIFICITY):
    """Sensitivity per type when the threshold is set on the SAME slices (optimistic).

    Only for comparing models at an equal false-alarm rate, never as the headline result.
    """
    label, probability = np.asarray(label), np.asarray(probability)
    threshold = np.quantile(probability[label == "Normal"], specificity)
    return {f"sensitivity_{name.lower()}": round(float((probability[label == name] > threshold).mean()), 4)
            for name in TYPES}


def per_fold_scores(table, threshold=None):
    """scores() for each fold on its own: {fold: {score: value}}. Same threshold rule as
    scores_with_interval. Shows how much the result moves from one fold to the next."""
    if threshold is None:
        threshold = thresholds_from_other_folds(table.probability, table.label != "Normal", table.fold)
    alarm = (table.probability > threshold).to_numpy()
    out = {}
    for k in sorted(table.fold.unique()):
        rows = (table.fold == k).to_numpy()
        part = scores(table.label[rows], table.probability[rows], alarm[rows])
        out[int(k)] = {name: round(float(v), 4) for name, v in part.items()}
    return out


def _sensitivity_within_folds(label, probability, fold, specificity):
    """Threshold per fold on that fold's own normal slices, then sensitivity per type, pooled."""
    alarm = np.zeros(len(label), bool)
    for k in np.unique(fold):
        rows = fold == k
        alarm[rows] = probability[rows] > np.quantile(probability[rows & (label == "Normal")], specificity)
    return {f"sensitivity_{name.lower()}": alarm[label == name].mean() for name in TYPES}


def sensitivity_at_specificity_with_interval(table, specificity=SPECIFICITY, repeats=2000, seed=0):
    """Sensitivity when each fold's threshold gives exactly 95% specificity on its own normal slices.

    Optimistic (the threshold sees the scored normals) but equal for every model, so it is used only
    to compare models at the same false-alarm rate. The bootstrap draws whole scan groups and sets
    the thresholds again inside every draw.
    """
    label, probability, fold = (table[c].to_numpy() for c in ("label", "probability", "fold"))
    codes, groups = pd.factorize(table.scan)
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(codes == g) for g in range(len(groups))]
    draws = []
    for _ in range(repeats):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))])
        draws.append(_sensitivity_within_folds(label[rows], probability[rows], fold[rows], specificity))
    low, high = pd.DataFrame(draws).quantile([0.025, 0.975]).to_numpy()
    point = _sensitivity_within_folds(label, probability, fold, specificity)
    return {k: [round(float(v), 4) for v in (point[k], low[i], high[i])] for i, k in enumerate(point)}
