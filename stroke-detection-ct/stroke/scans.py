"""Group slices that come from the same CT scan.

The data set has no patient IDs. However, every DICOM file keeps its SOP Instance UID, and
scanners build that number from the device, the time and a counter. Slices of one scan
therefore share most of it. The UIDs are used only here, to make an anonymous group number;
they are never saved or published. Two scans of one patient can still be in two groups.
"""
import cv2
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SIEMENS = "1.3.12.2.1107."
GE = "1.2.840.113619."
TOSHIBA = "1.2.392.200036.9116."


def scan_key(uid, spacing, settings):
    """Return (key, time). Slices with equal keys (and close times) share a scan."""
    parts = uid.split(".")
    if uid.startswith(GE):  # the last two numbers count the series and the slice
        return "G" + ".".join(parts[:-2]), 0
    if uid.startswith(TOSHIBA):  # third or second from the end: time in seconds
        seconds = next((int(p) for p in (parts[-2], parts[-3]) if len(p) == 10), 0)
        return "T" + ".".join(parts[:-3]), seconds
    if uid.startswith(SIEMENS):  # a 20-digit session stamp, then a counter
        return "S" + ".".join(parts[:9]) + parts[-1][:20] + spacing, 0
    return "O" + ".".join(parts[:5]) + spacing + settings, 0  # cautious: may merge scans


def scan_groups(keys, times, max_gap=120):
    """Integer group per slice; a pause longer than max_gap seconds starts a new scan."""
    t = pd.DataFrame({"key": keys, "time": times}).sort_values(["key", "time"])
    new = (t.key != t.key.shift()) | (t.time.diff().abs() > max_gap)
    return new.cumsum().sort_index().to_numpy() - 1


def thumbnail(image, size=48):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def similarity(thumbnails):
    """Pairwise Pearson correlation between thumbnails."""
    x = np.asarray(thumbnails, np.float32).reshape(len(thumbnails), -1)
    x = x - x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x @ x.T


def merge_twins(groups, sim, threshold=0.99):
    """Join groups that contain practically identical images."""
    codes, _ = pd.factorize(groups)
    i, j = np.where(np.triu(sim > threshold, k=1))
    n = codes.max() + 1
    graph = coo_matrix((np.ones(len(i)), (codes[i], codes[j])), shape=(n, n))
    return connected_components(graph, directed=False)[1][codes]
