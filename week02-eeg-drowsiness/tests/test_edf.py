import numpy as np
import pytest

from eeg.edf import read_edf, write_edf


def test_round_trip_two_channels(tmp_path):
    fs = 160
    t = np.arange(10 * fs) / fs
    a = 40 * np.sin(2 * np.pi * 10 * t)
    b = 5 * np.cos(2 * np.pi * 3 * t)
    write_edf(tmp_path / "x.edf", {"Oz.": a, "Fz.": b}, fs)
    got_fs, ch = read_edf(tmp_path / "x.edf")
    assert got_fs == fs
    assert list(ch) == ["Oz.", "Fz."]
    # step is 1000/65535 = 0.0153 uV, so the error must stay below one step
    assert np.max(np.abs(ch["Oz."] - a)) < 0.016
    assert np.max(np.abs(ch["Fz."] - b)) < 0.016


def test_partial_last_second_is_dropped(tmp_path):
    write_edf(tmp_path / "x.edf", {"A": np.zeros(250 + 100)}, 250)
    fs, ch = read_edf(tmp_path / "x.edf")
    assert len(ch["A"]) == 250


def test_out_of_range_raises(tmp_path):
    with pytest.raises(ValueError):
        write_edf(tmp_path / "x.edf", {"A": np.full(160, 600.0)}, 160)


def test_not_edf_raises(tmp_path):
    p = tmp_path / "x.edf"
    p.write_bytes(b"hello" * 100)
    with pytest.raises(ValueError):
        read_edf(p)


def test_different_rates_raise(tmp_path):
    write_edf(tmp_path / "x.edf", {"A": np.zeros(320), "B": np.zeros(320)}, 160)
    raw = bytearray((tmp_path / "x.edf").read_bytes())
    # change channel B's samples-per-record field (header offset 256 + 216*2 + 8)
    pos = 256 + 216 * 2 + 8
    raw[pos:pos + 8] = b"80      "
    (tmp_path / "y.edf").write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        read_edf(tmp_path / "y.edf")


def test_pick_channel_and_alpha_through_edf(tmp_path):
    from check_public import pick, rel_alpha
    from eeg.synthetic import synthetic_eeg
    fs = 160
    _, closed = synthetic_eeg(fs=fs, alpha_rms=9.0, seed=1)
    _, opened = synthetic_eeg(fs=fs, alpha_rms=3.0, seed=1)
    write_edf(tmp_path / "c.edf", {"Fz..": opened, "Oz..": closed}, fs)
    got_fs, ch = read_edf(tmp_path / "c.edf")
    assert pick(ch) == "Oz.."
    direct = rel_alpha(closed, fs, 60.0)
    assert abs(rel_alpha(ch["Oz.."], got_fs, 60.0) - direct) < 0.05
    assert direct > rel_alpha(opened, fs, 60.0) + 20
    with pytest.raises(KeyError):
        pick({"Fz..": 0})
