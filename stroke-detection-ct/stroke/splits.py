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
