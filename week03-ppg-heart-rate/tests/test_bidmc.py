import numpy as np
import pytest

from ppg.bidmc import load_recording, reference_hr


def _write(tmp_path, n=1251, fs=125, hr=(80, 82, 84, 0, 90, 91, 92, 93, 94, 95, 96)):
    t = np.round(np.arange(n) / fs, 3)
    sig = tmp_path / "s.csv"
    with open(sig, "w") as f:
        f.write("Time [s], RESP, PLETH, V, AVR, II\n")
        for ti in t:
            f.write(f"{ti:g},0.1,{np.sin(ti):.5f},0.2,0.3,0.4\n")
    num = tmp_path / "n.csv"
    with open(num, "w") as f:
        f.write("Time [s], HR, PULSE, RESP, SpO2\n")
        for i, h in enumerate(hr):
            f.write(f"{i},{h},{h},20,97\n")
    return sig, num


def test_sampling_rate_is_right_even_with_times_rounded_to_1_ms(tmp_path):
    fs, x, rt, hr = load_recording(*_write(tmp_path))
    assert fs == pytest.approx(125.0, rel=1e-3)  # the median step of rounded times would give 100


def test_picks_the_pleth_and_hr_columns(tmp_path):
    fs, x, rt, hr = load_recording(*_write(tmp_path))
    assert x[100] == pytest.approx(np.sin(100 / 125), abs=1e-4)
    assert hr[0] == 80 and len(rt) == 11


def test_reference_hr_is_the_window_mean():
    rt = np.arange(10.0)
    assert reference_hr(rt, np.arange(60.0, 70.0), 2, 6) == pytest.approx(63.5)


def test_reference_hr_is_nan_when_the_monitor_lost_the_reading():
    rt = np.arange(10.0)
    hr = np.full(10, 80.0)
    hr[3] = 0
    assert np.isnan(reference_hr(rt, hr, 2, 6))
    assert np.isnan(reference_hr(rt, hr, 20, 30))  # no samples there


def test_bad_layout_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a, b\n1,2,3\n")
    with pytest.raises(Exception):
        load_recording(p, p)
