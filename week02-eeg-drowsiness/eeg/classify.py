"""Alert vs drowsy classifier on window features, and ways to test it honestly.

Small on purpose: three log-features, a logistic regression written in numpy (so the trained
model is just 3 weights and a bias that a microcontroller can evaluate), and three ways to split
the data into training and test parts.
"""
import numpy as np

from .features import FEATURES, feature_series

USED = ("theta_alpha", "slow_fast", "rel_beta")  # columns of the Day 4 table, used as log values


def log_features(table):
    """Log of the USED columns of a Day 4 feature table (log makes ratios symmetric)."""
    idx = [FEATURES.index(name) for name in USED]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.asarray(table, dtype=float)[:, idx])


def baseline_normalize(feats, n_baseline):
    """Subtract each feature's median over the first n_baseline windows (the person's own
    calibration period, assumed alert). The result means "change from this person's normal"."""
    if n_baseline < 1 or n_baseline > len(feats):
        raise ValueError("n_baseline must be between 1 and the number of windows")
    return feats - np.nanmedian(feats[:n_baseline], axis=0)


def fit_logistic(X, y, l2=1.0, iters=50):
    """Logistic regression by Newton steps. Features are standardised first; l2 is a ridge
    penalty. Returns a dict with mean, scale, w, b (so a device needs only these numbers)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
        raise ValueError("X must be 2-D with one label per row")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinity")
    if set(np.unique(y)) - {0.0, 1.0}:
        raise ValueError("labels must be 0 or 1")
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0
    Z = np.hstack([(X - mean) / scale, np.ones((len(X), 1))])
    beta = np.zeros(Z.shape[1])
    penalty = l2 * np.eye(Z.shape[1])
    penalty[-1, -1] = 0.0  # do not penalise the bias
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        grad = Z.T @ (p - y) + penalty @ beta
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + penalty + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return {"mean": mean, "scale": scale, "w": beta[:-1], "b": beta[-1]}


def predict_proba(model, X):
    z = ((np.asarray(X, float) - model["mean"]) / model["scale"]) @ model["w"] + model["b"]
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def balanced_accuracy(y, pred):
    """Mean of the share of alert windows and of drowsy windows that are right.
    50 % is chance whatever the class sizes are."""
    y, pred = np.asarray(y), np.asarray(pred)
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError("need both classes")
    return 0.5 * ((pred[y == 0] == 0).mean() + (pred[y == 1] == 1).mean())


def person_windows(x, fs, drowsy_from, n_baseline_s=120.0, window_s=8.0, step_s=1.0):
    """Features and labels for one recording that is alert until drowsy_from seconds.

    Returns (log features, labels, is_baseline). Windows that straddle drowsy_from are dropped
    (NaN). is_baseline marks windows that lie inside the first n_baseline_s seconds.
    """
    centres, table = feature_series(x, fs, window_s, step_s)
    starts, ends = centres - window_s / 2, centres + window_s / 2
    y = np.where(ends <= drowsy_from, 0.0, np.where(starts >= drowsy_from, 1.0, np.nan))
    base = ends <= n_baseline_s
    return log_features(table), y, base


def _usable(F, y):
    return np.isfinite(F).all(axis=1) & np.isfinite(y)


def random_window_cv(people, k=5, seed=0, l2=1.0):
    """LEAKY test: all windows of all people are shuffled into k folds. Windows overlap and come
    from the same people as the training windows. Returns balanced accuracy per fold."""
    F = np.vstack([p["F"] for p in people])
    y = np.concatenate([p["y"] for p in people])
    ok = _usable(F, y)
    F, y = F[ok], y[ok]
    folds = np.random.default_rng(seed).permutation(len(y)) % k
    scores = []
    for f in range(k):
        m = fit_logistic(F[folds != f], y[folds != f], l2)
        scores.append(balanced_accuracy(y[folds == f], predict_proba(m, F[folds == f]) > 0.5))
    return np.array(scores)


def leave_one_person_out(people, l2=1.0, columns=None):
    """HONEST test: train on all other people, test on the one left out.
    columns: optional list of feature columns to use. Returns balanced accuracy per person.
    Windows in the person's calibration period are not scored (the model may be using them)."""
    cols = slice(None) if columns is None else columns
    scores = []
    for i, test in enumerate(people):
        rest = [p for j, p in enumerate(people) if j != i]
        Ftr = np.vstack([p["F"][:, cols] for p in rest])
        ytr = np.concatenate([p["y"] for p in rest])
        ok = _usable(Ftr, ytr)
        m = fit_logistic(Ftr[ok], ytr[ok], l2)
        Fte, yte = test["F"][:, cols], test["y"]
        ok = _usable(Fte, yte) & ~test["base"]
        scores.append(balanced_accuracy(yte[ok], predict_proba(m, Fte[ok]) > 0.5))
    return np.array(scores)
