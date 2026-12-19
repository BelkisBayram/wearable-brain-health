"""Scanner settings from the DICOM header. Nothing here looks at the pixels.

If a model can guess "stroke" from these numbers alone, the data set contains a shortcut.
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from stroke.data import read_header
from stroke.scans import GE, SIEMENS, TOSHIBA

BRANDS = {GE: "GE", SIEMENS: "Siemens", TOSHIBA: "Toshiba"}


def brand(uid):
    """Scanner brand from the manufacturer's prefix of the technical number (which is not kept)."""
    return next((name for prefix, name in BRANDS.items() if uid.startswith(prefix)), "Other")


def as_list(value):
    """A DICOM tag can hold nothing, one number or several."""
    if value is None or value == "":
        return []
    return [float(v) for v in value] if hasattr(value, "__iter__") else [float(value)]


def settings_of(ds):
    """One dictionary of plain settings per slice."""
    level, width = as_list(ds.get("WindowCenter")), as_list(ds.get("WindowWidth"))
    spacing = float(ds.PixelSpacing[0])
    return {"brand": brand(str(ds.file_meta.MediaStorageSOPInstanceUID)),
            "slice_thickness": float(ds.SliceThickness),
            "pixel_spacing": spacing,
            "rows": int(ds.Rows), "columns": int(ds.Columns),
            "field_of_view": spacing * int(ds.Rows),
            "window_level": level[0] if level else -1.0,
            "window_width": width[0] if width else -1.0,
            "window_count": len(level),
            "bits_stored": int(ds.BitsStored),
            "signed": int(ds.PixelRepresentation),
            "intercept": float(ds.RescaleIntercept),
            "rescale_type": str(ds.get("RescaleType", "")),
            "has_padding_value": int("PixelPaddingValue" in ds)}


# Settings that describe the same thing are tested together.
GROUPS = {"Brand": ["brand"],
          "Slice thickness": ["slice_thickness"],
          "Pixel size and image size": ["pixel_spacing", "rows", "columns", "field_of_view"],
          "Display window": ["window_level", "window_width", "window_count"],
          "Number format": ["bits_stored", "signed", "intercept", "rescale_type", "has_padding_value"]}


def settings_table(index):
    """Same row order as `index`."""
    return pd.DataFrame([settings_of(read_header(r.label, r.image)) for r in index.itertuples()])


def one_hot(table):
    """Text columns (brand, rescale type) become 0/1 columns."""
    return pd.get_dummies(table, dtype=float)


def auc_within_window(scored, models, min_slices=100, min_per_class=20):
    """AUC inside groups that share one display window: here the window cannot be the clue.

    scored: slice table (label, image, stroke); models: {name: probabilities in the same order}.
    """
    table = settings_table(scored)
    window = (table.window_level.map("{:g}".format) + "/" + table.window_width.map("{:g}".format)).to_numpy()
    out = {}
    for value in pd.Series(window).value_counts().index:
        rows = window == value
        part = scored[rows]
        if rows.sum() < min_slices or part.stroke.nunique() < 2 or part.stroke.value_counts().min() < min_per_class:
            continue
        out[value] = {"slices": int(rows.sum()), "stroke_share": round(float(part.stroke.mean()), 3)}
        out[value] |= {name: round(float(roc_auc_score(part.stroke, p[rows])), 4)
                       for name, p in models.items()}
    return out
