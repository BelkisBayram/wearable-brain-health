"""Leakage-aware split: a locked test set plus 5 cross-validation folds."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

TEST = -1


def assign_folds(labels, groups, n_folds=5, test_parts=7, seed=42):
    """Return a fold per image: -1 is the locked test set (about 1/test_parts)."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    fold = np.full(len(labels), TEST)
    outer = StratifiedGroupKFold(test_parts, shuffle=True, random_state=seed)
    development, _ = next(outer.split(labels, labels, groups))
    inner = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(
            inner.split(development, labels[development], groups[development])):
        fold[development[val]] = k
    return fold


def threshold_scans(index, train, parts=8, seed=0, by="scan"):
    """About 1/parts of the training scan groups, stratified by class: they choose the threshold.

    index: table with columns label and scan; train: boolean mask of the training slices.
    by="image" keeps aside single slices instead of whole scans (only for the Day 6 random split).
    Returns a boolean mask of the slices kept aside (never used for training).
    """
    rows = np.flatnonzero(train)
    split = StratifiedGroupKFold(parts, shuffle=True, random_state=seed)
    _, held = next(split.split(rows, index.label.to_numpy()[rows], index[by].to_numpy()[rows]))
    out = np.zeros(len(index), bool)
    out[rows[held]] = True
    return out


def random_slice_folds(labels, n_folds=5, seed=0):
    """The common mistake (Day 6): folds drawn slice by slice, stratified by class, scans ignored."""
    labels = np.asarray(labels)
    fold = np.empty(len(labels), int)
    split = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, part) in enumerate(split.split(labels, labels)):
        fold[part] = k
    return fold


def seen_scan_share(scan, fold):
    """Share of slices whose scan also has slices in another fold, i.e. in the scoring model's
    training data (counting the few slices kept aside for the threshold as training data)."""
    scan, fold = np.asarray(scan), np.asarray(fold)
    seen = np.zeros(len(scan), bool)
    for k in np.unique(fold):
        rows = fold == k
        seen[rows] = np.isin(scan[rows], scan[~rows])
    return float(seen.mean())
