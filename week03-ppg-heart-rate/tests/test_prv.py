import numpy as np
import pytest

from ppg.bidmc import load_ecg_ppg
from ppg.prv import (beat_intervals, detect_r_peaks, drop_disagreeing, estimate_delay, hrv_metrics,
                     pair_beats, segment_metrics)


def beats(n=200, seed=0, mean=0.8, sd=0.04):
    rng = np.random.default_rng(seed)
    return 1.0 + np.cumsum(np.r_[0, rng.normal(mean, sd, n - 1)])


def test_r_peaks_found_on_spike_train():
    fs = 250
    t = np.arange(0, 60, 1 / fs)
    b = beats(60)
    b = b[b < 58]
    ecg = sum(np.exp(-0.5 * ((t - x) / 0.012) ** 2) for x in b) + 0.02 * np.random.default_rng(1).standard_normal(len(t))
    r = detect_r_peaks(ecg, fs)
    assert len(r) == len(b)
    assert np.max(np.abs(r - b)) < 0.02


def test_delay_longer_than_a_beat_interval_is_found_and_paired():
    r = beats(150, mean=0.6, sd=0.02)
    p = r + 0.45
    assert abs(estimate_delay(r, p) - 0.45) < 0.02
    # a delay of 0.95 s is longer than one beat (0.6 s): the shortest fitting delay is chosen, so
    # the pair is not wrong by a whole beat only in its label; the intervals are still the same beats
    p2 = r + 0.95
    pt = pair_beats(r, p2, estimate_delay(r, p2))
    iv = beat_intervals(r, pt)
    assert np.allclose(iv["pp"], iv["rr"], atol=1e-6)


def test_constant_delay_gives_identical_hrv():
    r = beats()
    iv = beat_intervals(r, pair_beats(r, r + 0.3, 0.3))
    a, b = hrv_metrics(iv["rr"], iv["k"]), hrv_metrics(iv["pp"], iv["k"])
    assert a == pytest.approx(b)


def test_delay_jitter_adds_a_known_amount_of_rmssd():
    # pp_k = rr_k + (d_k+1 - d_k); its successive difference adds a second difference of d, variance 6*sigma^2
    r = beats(4000, sd=0.03)
    sigma = 0.010
    p = r + 0.3 + sigma * np.random.default_rng(2).standard_normal(len(r))
    iv = beat_intervals(r, pair_beats(r, p, 0.3))
    a, b = hrv_metrics(iv["rr"], iv["k"])["rmssd"], hrv_metrics(iv["pp"], iv["k"])["rmssd"]
    expected = np.sqrt(a ** 2 + 6 * (sigma * 1000) ** 2)
    assert b == pytest.approx(expected, rel=0.05)
    assert b > a


def test_gap_does_not_make_a_fake_jump():
    x = np.array([800.0, 800, 800, 800, 800, 800])
    k = np.array([0, 1, 2, 10, 11, 12])  # a gap between 2 and 10
    assert hrv_metrics(x, k)["rmssd"] == 0.0
    y = np.array([800.0, 800, 800, 1000, 1000, 1000])
    assert hrv_metrics(y, k)["rmssd"] == 0.0           # the jump is inside the gap
    assert hrv_metrics(y, np.arange(6))["rmssd"] > 50  # without the gap it is counted


def test_missed_beat_and_missing_pulse_are_dropped():
    r = beats(40, mean=0.8, sd=0.0)
    p = r + 0.3
    r_missed = np.delete(r, 20)            # one missed R peak: one interval of 1.6 s
    pt = pair_beats(r_missed, p, 0.3)
    iv = beat_intervals(r_missed, pt)
    assert len(iv["rr"]) == len(r_missed) - 1 - 1  # the doubled interval is gone
    assert np.all(np.abs(iv["rr"] - 800) < 1)
    pt2 = pair_beats(r, np.delete(p, 10), 0.3)     # one missing pulse
    assert np.isnan(pt2).sum() == 1
    assert len(beat_intervals(r, pt2)["rr"]) == len(r) - 1 - 2


def test_one_pulse_goes_to_one_beat_only():
    r = np.array([1.0, 1.1])
    p = np.array([1.3])
    pt = pair_beats(r, p, 0.3)
    assert np.isfinite(pt).sum() == 1 and pt[0] == 1.3


def test_drop_disagreeing_and_segments():
    r = beats(200, sd=0.03)
    p = r + 0.3
    p[50] += 0.2                           # one badly placed pulse peak
    iv = beat_intervals(r, pair_beats(r, p, 0.3, tol=0.3))
    clean = drop_disagreeing(iv, 50.0)
    assert len(clean["rr"]) == len(iv["rr"]) - 2 and np.all(np.abs(clean["pp"] - clean["rr"]) <= 50)
    segs = segment_metrics(clean, seg_s=60.0, min_beats=30)
    assert len(segs) >= 2 and all(s["n"] >= 30 for s in segs)


def test_bad_arguments():
    with pytest.raises(ValueError):
        hrv_metrics([800.0, 810.0])
    with pytest.raises(ValueError):
        beat_intervals(np.array([1.0, 2.0]), np.array([1.3]))
    with pytest.raises(ValueError):
        detect_r_peaks(np.zeros(10), 125)


def test_load_ecg_ppg_columns(tmp_path):
    f = tmp_path / "s.csv"
    with open(f, "w") as fh:
        fh.write("Time [s], RESP, PLETH, V, AVR, II\n")
        for i in range(1251):
            fh.write(f"{round(i / 125, 3):g},0.1,{i},0.2,0.3,{-i}\n")
    fs, pl, ecg = load_ecg_ppg(str(f))
    assert fs == pytest.approx(125.0)
    assert pl[5] == 5 and ecg[5] == -5
