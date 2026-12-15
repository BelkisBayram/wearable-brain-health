"""Find and read the TEKNOFEST-2021 stroke CT slices.

The images are never committed to this repository. Run scripts/download_data.sh first.
"""
from pathlib import Path

import cv2
import pandas as pd
import pydicom

# Folder name -> label. "Normal" also contains chronic ischaemic findings.
CLASSES = {"Normal": 0, "Ischemia": 1, "Bleeding": 2}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "teknofest"


def build_index(root=DEFAULT_ROOT):
    """One row per slice: image id, label name, stroke (0/1)."""
    rows = [{"image": path.stem, "label": name, "stroke": int(name != "Normal")}
            for name in CLASSES
            for path in sorted((Path(root) / name / "DICOM").glob("*.dcm"))]
    if not rows:
        raise FileNotFoundError(f"No images under {root}. Run scripts/download_data.sh")
    return pd.DataFrame(rows)


def read_header(label, image, root=DEFAULT_ROOT):
    """DICOM tags without the pixels (fast)."""
    return pydicom.dcmread(Path(root) / label / "DICOM" / f"{image}.dcm",
                           stop_before_pixels=True, force=True)


def read_png(label, image, root=DEFAULT_ROOT):
    """The rendered slice as a 2-D uint8 image."""
    path = Path(root) / label / "PNG" / f"{image}.png"
    out = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if out is None:
        raise OSError(f"Cannot read {path}")
    return out
