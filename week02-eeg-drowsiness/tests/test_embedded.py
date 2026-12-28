import re
import subprocess

import numpy as np
import pytest

from eeg.classify import predict_proba
from eeg.streaming import (COMPILER, EMBEDDED, features_from_power, make_model,
                           reference_band_powers, run_stream, state_size)
from eeg.synthetic import add_blinks, synthetic_eeg, synthetic_state_eeg

pytestmark = pytest.mark.skipif(COMPILER is None, reason="needs a C compiler")
FS = 250


def sine(f, amp, seconds=40, fs=FS):
    t = np.arange(seconds * fs) / fs
    return amp * np.sin(2 * np.pi * f * t)


def test_matches_scipy_reference():
    _, x = synthetic_eeg(90, FS, alpha_rms=6, seed=3)
    res = run_stream(x, FS)
    ends, ref = reference_band_powers(x, FS)
    assert [r["end_second"] for r in res] == list(ends)
    got = np.array([r["power"] for r in res])
    np.testing.assert_allclose(got, ref, rtol=1e-3)


@pytest.mark.parametrize("freq, band", [(2, 0), (6, 1), (10, 2), (20, 3)])
def test_a_sine_lands_mostly_in_its_own_band(freq, band):
    res = run_stream(sine(freq, 10), FS)
    assert np.argmax(res[-1]["power"]) == band


def test_one_result_per_second_from_the_tenth():
    res = run_stream(sine(10, 10, seconds=60), FS)
    assert [r["end_second"] for r in res] == list(range(10, 61))
    assert run_stream(sine(10, 10, seconds=9), FS) == []


def test_other_sampling_rates_work():
    for fs in (100, 128, 256, 500, 1000):
        res = run_stream(sine(10, 10, seconds=20, fs=fs), fs)
        assert np.argmax(res[-1]["power"]) == 2 and len(res) == 11


def test_features_do_not_change_when_signal_is_scaled():
    _, x = synthetic_eeg(40, FS, seed=1)
    a, b = run_stream(x, FS), run_stream(0.3 * x, FS)
    np.testing.assert_allclose([r["feat"] for r in a], [r["feat"] for r in b], atol=1e-3)


def test_features_follow_the_power_formulas():
    _, x = synthetic_eeg(40, FS, seed=2)
    res = run_stream(x, FS)
    np.testing.assert_allclose([r["feat"] for r in res],
                               features_from_power([r["power"] for r in res]), atol=2e-3)


def test_status_calibrating_then_scored():
    _, x = synthetic_eeg(150, FS, seed=4)
    res = run_stream(x, FS, make_model())
    status = {r["end_second"]: r["status"] for r in res}
    assert status[10] == status[120] == "calibrating"
    assert status[121] == status[150] == "scored"


def test_probability_matches_numpy_logistic():
    model = {"mean": np.array([0.1, -0.2, 0.05]), "scale": np.array([0.7, 1.3, 0.9]),
             "w": np.array([1.5, -0.8, 2.0]), "b": -0.3}
    cmodel = make_model(model["mean"], model["scale"], model["w"], model["b"])
    _, x = synthetic_eeg(200, FS, seed=5)
    res = run_stream(x, FS, cmodel)
    cal = [r["feat"] for r in res if r["status"] == "calibrating"]
    base = np.mean(cal, axis=0)
    scored = [r for r in res if r["status"] == "scored"]
    ref = predict_proba(model, np.array([r["feat"] for r in scored]) - base)
    np.testing.assert_allclose([r["prob_drowsy"] for r in scored], ref, atol=1e-4)
    assert all(r["drowsy"] == (r["prob_drowsy"] > 0.5) for r in scored)


def test_blink_rejects_exactly_the_windows_that_contain_it():
    _, x = synthetic_eeg(120, FS, alpha_rms=6, seed=6)
    res = run_stream(add_blinks(x, FS, [50.0]), FS)
    rejected = [r["end_second"] for r in res if r["status"] == "rejected"]
    # the 0.3 s blink straddles 50 s, so it sits in seconds 49-50 and 50-51: windows ending 50 to 58
    assert rejected == list(range(50, 59))
    assert run_stream(x, FS)[0]["status"] == "calibrating"
    assert all(r["status"] != "rejected" for r in run_stream(x, FS))


def test_rejected_windows_do_not_enter_the_baseline():
    _, x = synthetic_eeg(150, FS, seed=7)
    clean = run_stream(x, FS, make_model(w=(1, 1, 1)))
    blinky = run_stream(add_blinks(x, FS, [60.0, 61.0, 62.0]), FS, make_model(w=(1, 1, 1)))
    last_clean, last_blinky = clean[-1], blinky[-1]
    assert last_blinky["status"] == "scored"
    # the baseline came from fewer windows, but it is still the baseline of normal EEG
    assert abs(last_blinky["prob_drowsy"] - last_clean["prob_drowsy"]) < 0.1


def test_flat_signal_is_rejected_without_nan():
    res = run_stream(np.zeros(20 * FS), FS)
    assert len(res) == 11 and all(r["status"] == "rejected" for r in res)
    assert all(np.isfinite(r["prob_drowsy"]) for r in res)


def test_unchanged_eeg_is_scored_alert_and_theta_growth_drowsy():
    knots = lambda a, b: [(0, a), (240, a), (240.01, b), (360, b)]
    _, x = synthetic_state_eeg(360, FS, knots(2, 7), knots(3, 2), knots(5, 2.5), seed=8)
    cmodel = make_model(w=(5.0, 0.0, 0.0), b=-2.0)  # only the theta/alpha change counts
    res = [r for r in run_stream(x, FS, cmodel) if r["status"] == "scored"]
    alert = [r["prob_drowsy"] for r in res if r["end_second"] <= 240]
    drowsy = [r["prob_drowsy"] for r in res if r["end_second"] >= 250]
    assert np.mean(alert) < 0.3 < 0.7 < np.mean(drowsy)


def test_bad_sampling_rate_is_refused():
    for fs in (50, 99, 1001, 4000):
        with pytest.raises(ValueError):
            run_stream(np.zeros(10), fs)


def test_state_is_small():
    assert state_size() < 600


def test_example_program_agrees_with_python_wrapper(tmp_path):
    exe = tmp_path / "eeg_demo"
    subprocess.run([COMPILER, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(EMBEDDED), str(EMBEDDED / "example_main.c"),
                    str(EMBEDDED / "eeg_stream.c"), "-lm", "-o", str(exe)], check=True)
    nums = [float(v) for v in re.findall(r"-?\d[\d.]*(?:e[-+]?\d+)?(?=f)", (EMBEDDED / "eeg_model.h").read_text())]
    model = make_model(nums[0:3], nums[3:6], nums[6:9], nums[9])
    _, x = synthetic_eeg(150, FS, seed=9)
    out = subprocess.run([str(exe), str(FS)], input="\n".join(f"{v:.6f}" for v in x),
                         capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    ref = run_stream(np.round(x, 6), FS, model)
    assert len(out) == len(ref)
    for line, r in zip(out, ref):
        end, status, prob, drowsy = line.split()
        assert int(end) == r["end_second"] and status == r["status"]
        assert abs(float(prob) - (r["prob_drowsy"] if status == "scored" else 0)) < 1e-3
