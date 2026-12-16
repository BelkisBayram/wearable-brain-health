"""Day 2: DICOM -> small HU images (local cache only) and a table that describes every lesion.

The locked test set (fold -1) is skipped here: its files are not opened.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from stroke.data import DEFAULT_ROOT
from stroke.hu import SIZE, read_hu, to_small
from stroke.lesion import (coloured_pixels, head_mask, keep_inside_head, measure, read_mask,
                           small_mask, tissue)
from stroke.splits import TEST

CACHE = BASE / "data/cache"


def process(job):
    label, image = job
    hu, (row_mm, col_mm) = read_hu(label, image)
    small = to_small(hu)
    png = cv2.imread(str(DEFAULT_ROOT / label / "PNG" / f"{image}.png"), cv2.IMREAD_UNCHANGED)
    info = {"image": image, "png_has_drawing": bool(coloured_pixels(png).any()),
            "soft_tissue_hu": tissue(small, head_mask(small))}
    if label == "Normal":
        return small.round().astype(np.int16), np.zeros((SIZE, SIZE), bool), info
    marked = read_mask(label, image)
    mask = keep_inside_head(marked, head_mask(hu))
    mm = max(hu.shape) / SIZE * (row_mm + col_mm) / 2
    info |= {"area_cm2": mask.sum() * row_mm * col_mm / 100,
             "regions": cv2.connectedComponents(mask.astype(np.uint8))[0] - 1,
             "removed_cm2": (marked & ~mask).sum() * row_mm * col_mm / 100}
    mask = small_mask(mask)
    info |= measure(small, mask, mm)
    return small.round().astype(np.int16), mask, info


def quartiles(values):
    return [round(float(v), 2) for v in values.quantile([0.25, 0.5, 0.75])]


def draw(table, path):
    styles = (("Ischemia", "#d98032"), ("Bleeding", "#b23a48"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for name, colour in styles:
        t = table[table.label == name]
        a.hist(t.minus_mirror_hu, bins=np.arange(-40, 81, 2), color=colour, alpha=0.75,
               label=name)
        b.hist(t.area_cm2, bins=np.geomspace(0.1, 100, 31), color=colour, alpha=0.6, label=name)
    a.axvline(0, color="#444444", lw=1, ls="--")
    a.set(xlabel="Lesion minus opposite side (HU)", ylabel="CT slices",
          title="Ischemia is slightly darker, blood much brighter")
    b.set_xscale("log")
    b.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    b.set(xlabel="Lesion area in the slice (cm², log scale)", ylabel="CT slices",
          title="Lesion size varies a lot")
    for ax in (a, b):
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def main():
    split = pd.read_csv(BASE / "splits/split_v2.csv")
    split = split[split.fold != TEST].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    shape = (len(split), SIZE, SIZE)
    images = np.lib.format.open_memmap(CACHE / "hu.npy", "w+", np.int16, shape)
    masks = np.lib.format.open_memmap(CACHE / "mask.npy", "w+", bool, shape)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, (hu, mask, info) in enumerate(pool.map(process, zip(split.label, split.image), chunksize=16)):
            images[i], masks[i] = hu, mask
            rows.append(info)
    split.to_csv(CACHE / "index.csv", index=False)

    table = split.merge(pd.DataFrame(rows), on="image", validate="one_to_one")
    lesions = table[table.stroke == 1].astype({"regions": int})
    columns = ["image", "label", "scan", "fold", "area_cm2", "regions", "lesion_hu", "minus_ring_hu",
               "minus_mirror_hu", "mirror_overlap", "mirror_match", "removed_cm2"]
    lesions[columns].round(3).to_csv(BASE / "results/day02_lesions.csv", index=False, lineterminator="\n")

    drawn = table[table.png_has_drawing]
    report = {"slices": len(table), "locked_test_slices_opened": int((table.fold == TEST).sum()),
              "median_soft_tissue_hu": table.groupby("label").soft_tissue_hu.median().round(1).to_dict(),
              "png_with_drawing": {c: int((drawn.label == c).sum()) for c in ("Normal", "Ischemia", "Bleeding")},
              "png_with_drawing_scans": int(drawn.scan.nunique()),
              "masks_with_non_lesion_mark_removed": int((lesions.removed_cm2 > 0).sum())}
    for name, t in lesions.groupby("label"):
        contrast = t.minus_mirror_hu.dropna()
        sign = -1 if name == "Ischemia" else 1
        report[name] = {
            "slices": len(t), "scan_groups": int(t.scan.nunique()),
            "without_lesion_after_cleaning": int((t.area_cm2 == 0).sum()),
            "contrast_not_measurable": int(t.minus_mirror_hu.isna().sum()),
            "area_cm2_q25_q50_q75": quartiles(t.area_cm2),
            "share_smaller_than_1_cm2": round(float((t.area_cm2 < 1).mean()), 3),
            "minus_ring_hu_q25_q50_q75": quartiles(t.minus_ring_hu),
            "minus_mirror_hu_q25_q50_q75": quartiles(contrast),
            "share_with_expected_sign_mirror": round(float((sign * contrast > 0).mean()), 3),
            "share_weaker_than_5_hu_mirror": round(float((contrast.abs() < 5).mean()), 3),
            "share_mirror_overlap_over_10_percent": round(float((t.mirror_overlap > 0.1).mean()), 3),
            "median_mirror_match": round(float(t.mirror_match.median()), 3)}
    (BASE / "results/day02_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    draw(lesions, BASE / "figures/day02_lesions.png")


if __name__ == "__main__":
    main()
