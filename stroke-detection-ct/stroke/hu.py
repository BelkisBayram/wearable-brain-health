"""From DICOM file to a small square image in Hounsfield units (HU).

HU is the real density scale of CT: air -1000, water 0, brain about 30-40, fresh blood 50-90.
"""
from pathlib import Path

import cv2
import numpy as np
import pydicom

from stroke.data import DEFAULT_ROOT

SIZE = 256
HU_RANGE = (-200, 300)                       # everything the model may need: fat to skull
WINDOWS = ((40, 80), (35, 40), (60, 200))    # (level, width): brain, narrow "stroke", blood/bone


def read_hu(label, image, root=DEFAULT_ROOT):
    """Return (HU image, (row mm, column mm))."""
    ds = pydicom.dcmread(Path(root) / label / "DICOM" / f"{image}.dcm", force=True)
    hu = ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    return hu, tuple(float(v) for v in ds.PixelSpacing)


def pad_square(image, value):
    """Put the image in the middle of a square, so resizing never changes its proportions."""
    h, w = image.shape
    n = max(h, w)
    out = np.full((n, n), value, image.dtype)
    top, left = (n - h) // 2, (n - w) // 2
    out[top:top + h, left:left + w] = image
    return out


def to_small(hu, size=SIZE):
    """Clip first (metal can reach 20,000 HU and would smear), then pad and resize."""
    square = pad_square(np.clip(hu, *HU_RANGE), HU_RANGE[0])
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def to_windows(hu, windows=WINDOWS):
    """Three contrast settings as three channels, each scaled to 0-1: shape (3, H, W)."""
    return np.stack([np.clip((hu - level) / width + 0.5, 0, 1) for level, width in windows]
                    ).astype(np.float32)
