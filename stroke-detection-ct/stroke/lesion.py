"""The radiologists' lesion outline, and how different the lesion is from healthy tissue."""
from pathlib import Path

import cv2
import numpy as np

from stroke.data import DEFAULT_ROOT
from stroke.hu import SIZE, pad_square

BRAIN = (0, 100)   # HU kept when measuring tissue: leaves out air, fat and skull


def coloured_pixels(png):
    """Pixels that are not grey. A CT slice is grey, so colour means something was drawn on it."""
    if png.ndim == 2:
        return np.zeros(png.shape, bool)
    rgb = png[..., :3].astype(int)
    return rgb.max(axis=2) - rgb.min(axis=2) > 25


def colour_mask(overlay):
    """The overlay PNG is a grey CT with the lesion painted in colour: find colour, fill holes."""
    coloured = coloured_pixels(overlay).astype(np.uint8)
    outlines, _ = cv2.findContours(coloured, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(coloured), outlines, -1, 1, -1).astype(bool)


def read_mask(label, image, root=DEFAULT_ROOT):
    path = Path(root) / label / "OVERLAY" / f"{image}.png"
    overlay = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if overlay is None:
        raise OSError(f"Cannot read {path}")
    return colour_mask(overlay)


def small_mask(mask, size=SIZE):
    square = pad_square(mask.astype(np.float32), 0)
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA) >= 0.5


def head_mask(hu):
    """Largest object denser than fat, with its holes filled (drops table and head holder)."""
    solid = cv2.morphologyEx((hu > -100).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    outlines, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not outlines:
        return np.zeros(hu.shape, bool)
    biggest = max(outlines, key=cv2.contourArea)
    return cv2.drawContours(np.zeros_like(solid), [biggest], -1, 1, -1).astype(bool)


def keep_inside_head(mask, head):
    """Drop marked regions that lie mostly outside the head.

    Some files carry a small orientation cube drawn by the viewing software. It is coloured like
    an annotation but it is not a lesion.
    """
    n, regions = cv2.connectedComponents(mask.astype(np.uint8))
    kept = [k for k in range(1, n) if head[regions == k].mean() >= 0.5]
    return np.isin(regions, kept)


def mirror_matrix(centre, angle):
    """Reflection across the line through `centre` at `angle` degrees (90 = vertical)."""
    a = np.deg2rad(2 * angle)
    m = np.array([[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]])
    return np.column_stack([m, np.asarray(centre) - m @ centre]).astype(np.float32)


def flip(image, matrix, fill=0.0):
    return cv2.warpAffine(image.astype(np.float32), matrix, image.shape[::-1],
                          flags=cv2.INTER_LINEAR, borderValue=fill)


def midline(hu):
    """Find the line that best folds the head onto itself: (matrix, match score).

    Every angle within 45 degrees of vertical is tried, then small sideways shifts.
    """
    head = head_mask(hu)
    if not head.any():
        return mirror_matrix((hu.shape[1] / 2, hu.shape[0] / 2), 90), 0.0
    ys, xs = np.nonzero(head)
    centre = np.array([xs.mean(), ys.mean()])
    soft = cv2.GaussianBlur(np.where(head, np.clip(hu, -100, 200), -100).astype(np.float32), (0, 0), 2)

    def score(angle, shift):
        a = np.deg2rad(angle)
        matrix = mirror_matrix(centre + shift * np.array([np.sin(a), -np.cos(a)]), angle)
        return np.corrcoef(soft.ravel(), flip(soft, matrix, -100).ravel())[0, 1], matrix

    best = max((score(a, 0)[0], a, 0) for a in range(45, 136, 3))
    for step in (1, 0.5):
        best = max((score(best[1] + da * step, best[2] + ds * step)[0], best[1] + da * step, best[2] + ds * step)
                   for da in range(-2, 3) for ds in range(-3, 4))
    return score(best[1], best[2])[1], float(best[0])


def tissue(hu, where):
    """Median HU of the brain tissue inside `where` (nan if there is too little)."""
    values = hu[where & (hu > BRAIN[0]) & (hu < BRAIN[1])]
    return float(np.median(values)) if values.size >= 5 else float("nan")


def measure(hu, mask, mm):
    """Compare the lesion with a ring around it and with the same place on the other side.

    hu and mask are the small square images, mm is the size of one of their pixels.
    """
    matrix, match = midline(hu)
    other_side = flip(mask, matrix) > 0.5

    def grow(millimetres):
        r = max(1, round(millimetres / mm))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(mask.astype(np.uint8), disk).astype(bool)

    ring = grow(10) & ~grow(3)
    inside = tissue(hu, mask)
    return {"lesion_hu": inside,
            "minus_ring_hu": inside - tissue(hu, ring),
            "minus_mirror_hu": inside - tissue(hu, other_side & ~mask),
            "mirror_overlap": float((other_side & mask).sum() / max(mask.sum(), 1)),
            "mirror_match": match}
