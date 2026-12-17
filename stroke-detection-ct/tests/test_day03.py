from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydicom.dataset import Dataset, FileMetaDataset

from stroke.evaluate import scores, scores_with_interval, thresholds_from_other_folds
from stroke.scans import GE
from stroke.settings import GROUPS, brand, one_hot, settings_of
from stroke.simple_features import simple_features
from stroke.splits import TEST
from tests.test_day02 import fake_head

BASE = Path(__file__).resolve().parents[1]


def fake_header():
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPInstanceUID = GE + "1.2.3"
    ds.SliceThickness, ds.PixelSpacing, ds.Rows, ds.Columns = 5, [0.5, 0.5], 512, 512
    ds.WindowCenter, ds.WindowWidth = [35, 700], [80, 3200]
    ds.BitsStored, ds.PixelRepresentation, ds.RescaleIntercept = 12, 0, -1024
    return ds


def test_settings_do_not_keep_the_technical_number():
    out = settings_of(fake_header())
    assert out["brand"] == "GE" and brand("9.9") == "Other"
    assert (out["window_level"], out["window_count"], out["field_of_view"]) == (35, 2, 256)
    assert not any(GE in str(v) for v in out.values())
    assert sorted(out) == sorted(c for group in GROUPS.values() for c in group)
    assert "brand_GE" in one_hot(pd.DataFrame([out]))


def test_lesion_makes_the_head_less_symmetric():
    healthy, bleeding = (simple_features(fake_head(10, hu)[0], 0.9) for hu in (None, 70))
    assert bleeding["asymmetry_p99"] > healthy["asymmetry_p99"] + 10
    assert bleeding["density_70_80"] > healthy["density_70_80"]
    assert bleeding["size_head_cm2"] == pytest.approx(healthy["size_head_cm2"])


def test_simple_features_survive_an_empty_slice():
    assert np.isfinite(list(simple_features(np.full((256, 256), -200.0), 0.9).values())).all()


def test_threshold_ignores_the_fold_it_is_used_on():
    p, fold = np.r_[np.linspace(0, 1, 101), np.full(50, 9.0)], np.r_[np.zeros(101), np.ones(50)]
    t = thresholds_from_other_folds(p, np.zeros(151), fold)
    assert t[0] == 9 and t[-1] == pytest.approx(0.95)


def test_weights_act_like_repeated_slices():
    rng = np.random.default_rng(0)
    label, p = rng.choice(["Normal", "Ischemia", "Bleeding"], 200), rng.random(200).round(2)
    w = rng.integers(0, 4, 200)
    weighted = scores(label, p, p > 0.7, w)
    repeated = scores(np.repeat(label, w), np.repeat(p, w), np.repeat(p, w) > 0.7)
    assert weighted == pytest.approx(repeated)


def test_interval_is_wider_when_slices_share_a_scan():
    rng = np.random.default_rng(1)
    label = np.repeat(rng.choice(["Normal", "Ischemia", "Bleeding"], 60), 10)
    p = np.repeat(rng.random(60), 10) + (label != "Normal") * 0.3
    t = pd.DataFrame({"label": label, "probability": p, "scan": np.repeat(range(60), 10),
                      "fold": np.repeat(np.arange(60) % 5, 10)})

    def width(table):
        value, low, high = scores_with_interval(table, 200)["auc"]
        assert low <= value <= high
        return high - low

    assert width(t) > 1.5 * width(t.assign(scan=range(600)))


def test_committed_predictions_cover_development_slices_once():
    split = pd.read_csv(BASE / "splits/split_v2.csv")
    wanted = split[split.fold != TEST].set_index("image")[["label", "scan", "fold"]]
    for _, p in pd.read_csv(BASE / "results/day03_predictions.csv").groupby("model"):
        assert p.image.is_unique
        pd.testing.assert_frame_equal(p.set_index("image")[["label", "scan", "fold"]].sort_index(),
                                      wanted.sort_index())
