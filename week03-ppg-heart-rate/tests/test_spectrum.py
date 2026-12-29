import numpy as np
import pytest

from ppg.peaks import detect_pulse_peaks, heart_rate
from ppg.spectrum import spectrum_hr, windowed_hr
from ppg.synthetic import synthetic_ppg

FS = 64


def test_pure_sine_is_found_exactly():
    t = np.arange(8 * FS) / FS
    hr, share = spectrum_hr(np.sin(2 * np.pi * 1.3 * t), FS)  # 78 bpm
    assert abs(hr - 78.0) < 0.3 and share > 0.5


@pytest.mark.parametrize("hr", [45, 70, 100, 140, 180])
def test_clean_ppg_rate_is_close(hr):
    _, x, _ = synthetic_ppg(30, FS, hr, hrv=0.0, noise=0.02, seed=1)
    assert abs(spectrum_hr(x[:8 * FS], FS)[0] - hr) < 1.0


def test_offset_and_scale_do_not_matter():
    _, x, _ = synthetic_ppg(30, FS, 85, noise=0.05, seed=2)
    a = spectrum_hr(x[:512], FS)[0]
    assert abs(a - spectrum_hr(10 * x[:512] + 123, FS)[0]) < 1e-6


def test_harmonic_rule_fixes_second_harmonic_pick():
    # Construct a window where the 2nd harmonic is the strongest line: the plain peak picks 160,
    # the harmonic-sum rule picks 80.
    t = np.arange(8 * FS) / FS
    x = 0.6 * np.sin(2 * np.pi * (80 / 60) * t) + 1.0 * np.sin(2 * np.pi * (160 / 60) * t)
    assert abs(spectrum_hr(x, FS, harmonics=False)[0] - 160) < 0.5
    assert abs(spectrum_hr(x, FS, harmonics=True)[0] - 80) < 0.5


def test_spectrum_beats_peak_counting_in_noise():
    err_spec, err_peak = [], []
    for seed in range(8):
        _, x, truth = synthetic_ppg(60, FS, 70, noise=0.4, seed=seed)
        peaks = detect_pulse_peaks(x, FS)
        c, hr, _ = windowed_hr(x, FS)
        for ci, h in zip(c, hr):
            if ci < 7 or ci > 53:
                continue
            m = (truth > ci - 4) & (truth < ci + 4)
            true_hr = 60 / np.mean(np.diff(truth[m]))
            p = peaks[(peaks > ci - 4) & (peaks < ci + 4)]
            err_spec.append(abs(h - true_hr)); err_peak.append(abs(heart_rate(p)[1] - true_hr))
    assert np.mean(err_spec) < 1.5 and np.mean(err_peak) > 10 * np.mean(err_spec)


def test_tracks_a_changing_rate():
    ramp = lambda s: 60 + 60 * min(max((s - 10) / 30, 0), 1)
    _, x, _ = synthetic_ppg(60, FS, ramp, noise=0.1, seed=4)
    c, hr, _ = windowed_hr(x, FS)
    true = np.array([np.mean([ramp(s) for s in np.linspace(ci - 4, ci + 4, 20)]) for ci in c])
    assert np.max(np.abs(hr - true)) < 5.0


def test_window_count_and_times():
    c, hr, q = windowed_hr(np.random.default_rng(0).standard_normal(30 * FS), FS, win=8, step=2)
    assert len(c) == len(hr) == len(q) == 12 and abs(c[0] - 4.0) < 1e-9 and abs(c[1] - 6.0) < 1e-9


def test_flat_signal_gives_nan():
    hr, share = spectrum_hr(np.ones(8 * FS), FS)
    assert np.isnan(hr) and share == 0.0


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        spectrum_hr(np.zeros(FS), FS)  # under 4 s
    with pytest.raises(ValueError):
        spectrum_hr(np.zeros(8 * FS), FS, low_bpm=100, high_bpm=50)
    with pytest.raises(ValueError):
        windowed_hr(np.zeros(4 * FS), FS, win=8)
    with pytest.raises(ValueError):
        windowed_hr(np.zeros(20 * FS), FS, step=0)
