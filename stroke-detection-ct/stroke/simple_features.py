"""A few hand-made numbers per slice: size, density and left-right difference.

They need no training and no lesion outline, so they show how far simple image analysis goes.
"""
import cv2
import numpy as np

from stroke.lesion import BRAIN, flip, head_mask, midline

DENSITY_EDGES = np.arange(0, 101, 10)   # HU


def simple_features(hu, mm):
    """hu: small square image in HU, mm: size of one of its pixels."""
    head = head_mask(hu)
    matrix, match = midline(hu)
    brain = head & (hu > BRAIN[0]) & (hu < BRAIN[1])
    out = {"size_head_cm2": head.sum() * mm ** 2 / 100,
           "size_brain_share": brain.sum() / max(head.sum(), 1),
           "size_bone_share": (head & (hu > 200)).sum() / max(head.sum(), 1)}

    values = hu[brain] if brain.any() else np.zeros(1)
    share = np.histogram(values, DENSITY_EDGES)[0] / values.size
    out |= {f"density_{low}_{low + 10}": s for low, s in zip(DENSITY_EDGES[:-1], share)}
    out |= {"density_mean": values.mean(), "density_sd": values.std()}

    # Difference to the mirror image, only where both sides are brain. The blur removes noise.
    smooth = cv2.GaussianBlur(np.clip(hu, *BRAIN).astype(np.float32), (0, 0), 3)
    both = brain & (flip(brain, matrix) > 0.5)
    difference = (smooth - flip(smooth, matrix))[both] if both.any() else np.zeros(1)
    out |= {f"asymmetry_p{q}": v for q, v in
            zip((50, 90, 99), np.percentile(np.abs(difference), (50, 90, 99)))}
    out["asymmetry_fold_match"] = match
    return out


GROUPS = {"Head size and shape": "size_", "Brain density": "density_",
          "Left-right difference": "asymmetry_"}   # name -> column prefix
