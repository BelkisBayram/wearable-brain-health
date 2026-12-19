"""Leakage-aware split: a locked test set plus 5 cross-validation folds."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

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


def threshold_scans(index, train, parts=8, seed=0):
    """About 1/parts of the training scan groups, stratified by class: they choose the threshold.

    index: table with columns label and scan; train: boolean mask of the training slices.
    Returns a boolean mask of the slices kept aside (never used for training).
    """
    rows = np.flatnonzero(train)
    split = StratifiedGroupKFold(parts, shuffle=True, random_state=seed)
    _, held = next(split.split(rows, index.label.to_numpy()[rows], index.scan.to_numpy()[rows]))
    out = np.zeros(len(index), bool)
    out[rows[held]] = True
    return out
