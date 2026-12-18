from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from stroke import cnn
from stroke.evaluate import paired_auc_difference, scores_with_interval
from stroke.splits import TEST
from tests.test_day02 import fake_head

BASE = Path(__file__).resolve().parents[1]


def test_windows_follow_the_hu_scale():
    x = torch.tensor([[[-200.0, 40.0, 300.0]]]) + cnn.OFFSET
    w = cnn.windows(x) * cnn.IMAGENET_STD + cnn.IMAGENET_MEAN
    assert w.shape == (1, 3, 1, 3)
    assert w[0, :, 0, 0].tolist() == pytest.approx([0, 0, 0], abs=1e-6)  # air is black in every window
    assert w[0, 0, 0, 1].item() == pytest.approx(0.5)              # brain window centred at 40 HU
    assert w[0, :, 0, 2].tolist() == pytest.approx([1, 1, 1], abs=1e-6)  # bone is white


def test_shrink_keeps_padding_at_zero():
    hu, _ = fake_head()
    out = cnn.shrink(np.clip(hu, -200, 300)[None], 64)
    assert out.shape == (1, 64, 64) and out.dtype == torch.float16
    assert out[0, 0, 0].item() == 0 and out.max().item() == pytest.approx(500, abs=1)


def test_augment_fills_corners_with_air_and_keeps_the_head():
    hu, _ = fake_head()
    x = cnn.shrink(np.clip(hu, -200, 300)[None].repeat(4, 0), 96)
    out = cnn.augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.min() >= 0
    assert (out > 100).float().mean(dim=(1, 2)).tolist() == pytest.approx(
        [(x[0] > 100).float().mean().item()] * 4, rel=0.25)


def test_model_starts_from_imagenet_file(tmp_path):
    model = cnn.build_model()
    weights = {k: torch.randn_like(v) if v.is_floating_point() else v
               for k, v in model.state_dict().items() if not k.startswith("fc.")}
    weights |= {"fc.weight": torch.zeros(1000, 512), "fc.bias": torch.zeros(1000)}
    torch.save(weights, tmp_path / "w.pth")
    loaded = cnn.build_model(tmp_path / "w.pth")
    assert torch.equal(loaded.conv1.weight, weights["conv1.weight"])
    assert loaded.get_classifier().out_features == 1


def test_training_learns_a_bright_spot():
    rng = np.random.default_rng(0)
    y = np.arange(64) % 2
    hu = [fake_head(rng.uniform(-10, 10), 75 if label else None)[0] for label in y]
    x = cnn.shrink(np.clip(hu, -200, 300), 64)
    model = cnn.build_model()
    history = cnn.train(model, x, y, epochs=4, batch=16, lr=2e-3, log=lambda info: None)
    assert len(history) == 4 and history[-1]["train_loss"] < history[0]["train_loss"]
    p = cnn.predict(model, x)
    assert p.shape == (64,) and ((p > 0) & (p < 1)).all()


def test_given_threshold_is_used():
    t = pd.DataFrame({"label": (["Normal"] * 4 + ["Ischemia", "Bleeding"] * 2) * 10,
                      "probability": [0.1, 0.2, 0.3, 0.6, 0.5, 0.9, 0.7, 0.8] * 10,
                      "scan": range(80), "fold": 0})
    out = scores_with_interval(t, repeats=20, threshold=0.55)
    assert out["specificity"][0] == pytest.approx(0.75)
    assert out["sensitivity_ischemia"][0] == pytest.approx(0.5)


def test_paired_difference_is_zero_for_the_same_model_and_positive_for_a_better_one():
    rng = np.random.default_rng(2)
    label = np.repeat(rng.choice(["Normal", "Ischemia", "Bleeding"], 80), 5)
    good = (label != "Normal") + rng.normal(0, 0.5, 400)
    weak = (label != "Normal") + rng.normal(0, 2.0, 400)
    scan = np.repeat(range(80), 5)
    same = paired_auc_difference(label, good, good, scan, repeats=50)
    assert all(v == [0, 0, 0] for v in same.values())
    better = paired_auc_difference(label, good, weak, scan, repeats=200)
    assert all(v[1] > 0 for v in better.values())


@pytest.mark.skipif(not (BASE / "results/day04_predictions.csv").exists(), reason="Day 4 not run")
def test_day04_predictions_never_mix_scans_and_skip_the_test_set():
    p = pd.read_csv(BASE / "results/day04_predictions.csv")
    split = pd.read_csv(BASE / "splits/split_v2.csv").set_index("image")
    assert not (split.loc[p.image].fold == TEST).any()
    assert p.image.is_unique and set(p.role) == {"scored", "threshold"}
    scored, threshold = p[p.role == "scored"], p[p.role == "threshold"]
    assert (scored.fold == 0).all() and (threshold.fold != 0).all()
    assert len(scored) == (split.fold == 0).sum()
    assert not set(scored.scan) & set(threshold.scan)
