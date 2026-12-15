"""Find and read the TEKNOFEST-2021 stroke CT slices.

The images are never committed to this repository. Run scripts/download_data.sh first.
"""
from pathlib import Path

import cv2
import pandas as pd

# Folder name -> label. "Normal" also contains chronic ischaemic findings.
CLASSES = {"Normal": 0, "Ischemia": 1, "Bleeding": 2}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "teknofest"


def build_index(root=DEFAULT_ROOT):
    """One row per image: file (relative path), label name, stroke (0/1)."""
    rows = []
    for name in CLASSES:
        for path in sorted((Path(root) / name / "PNG").glob("*.png")):
            rows.append({"file": f"{name}/PNG/{path.name}", "label": name,
                         "stroke": int(name != "Normal")})
    if not rows:
        raise FileNotFoundError(f"No images under {root}. Run scripts/download_data.sh")
    return pd.DataFrame(rows)


def read_gray(path):
    """Read a slice as a 2-D uint8 image."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return image
