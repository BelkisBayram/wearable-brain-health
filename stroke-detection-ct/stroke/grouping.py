"""Group slices that probably come from the same scan.

The public data has no patient IDs. Three visible clues are used instead:
1. near-identical whole images (correlation of small thumbnails above a threshold);
2. near-identical heads after cropping, so table and head position do not matter;
3. an unusual image size: such slices share a size because they share a scan.
Distant slices of one patient can still be missed, so this reduces leakage
but does not guarantee patient-level separation.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

STANDARD_SHAPE = (512, 512)


def thumbnail(image, size=48):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def head_thumbnail(image, size=64):
    """Thumbnail of the largest bright object (the head), without table or background."""
    mask = cv2.morphologyEx((image > 20).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        x, y, w, h = stats[k, :4]
        image = np.where(labels == k, image, 0).astype(np.uint8)[y:y + h, x:x + w]
    return thumbnail(image, size)


def similarity(thumbnails):
    """Pairwise Pearson correlation between thumbnails."""
    x = np.asarray(thumbnails, np.float32).reshape(len(thumbnails), -1)
    x = x - x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x @ x.T


def make_groups(thumbnails, heads, shapes, threshold=0.95):
    """Return one integer group id per image.

    Below 0.95 unrelated heads start to link and the groups merge into one giant group.
    """
    n = len(thumbnails)
    rows, cols = np.where(np.triu(
        (similarity(thumbnails) > threshold) | (similarity(heads) > threshold), k=1))
    rows, cols = list(rows), list(cols)
    first_with_shape = {}
    for i, shape in enumerate(map(tuple, shapes)):
        if shape == STANDARD_SHAPE:
            continue
        j = first_with_shape.setdefault(shape, i)
        if j != i:
            rows.append(j)
            cols.append(i)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]
