import numpy as np
import pytest

from ppg.motion import add_motion_artifact, synthetic_accel
from ppg.spectrum import spectrum_hr
from ppg.synthetic import synthetic_ppg

FS = 64


def test_shape_and_scale():
    acc, lines = synthetic_accel(30, FS, 2.0)
    assert acc.shape == (3, 30 * FS)
    assert np.allclose(acc.std(axis=1), 1.0)


def test_arm_swing_is_half_the_step_rate():
    acc, lines = synthetic_accel(30, FS, 2.0, drift=0.0, noise=0.0)
    assert np.allclose(lines(10.0), [1.0, 2.0, 4.0])
    # the strongest spectral line of an axis is a motion line (arm swing 1 Hz = 60 or step 2 Hz = 120)
    n = 8192
    p = np.abs(np.fft.rfft(acc[0] * np.hanning(acc.shape[1]), n)) ** 2
    peak = np.fft.rfftfreq(n, 1 / FS)[np.argmax(p)]
    assert min(abs(peak - 1.0), abs(peak - 2.0), abs(peak - 4.0)) < 0.05


def test_same_seed_same_signal_different_seed_differs():
    a, _ = synthetic_accel(20, FS, seed=1)
    b, _ = synthetic_accel(20, FS, seed=1)
    c, _ = synthetic_accel(20, FS, seed=2)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_drift_moves_the_motion_lines():
    _, lines = synthetic_accel(60, FS, 2.0, drift=0.1, seed=3)
    assert abs(lines(55.0)[1] - lines(0.0)[1]) > 0.01


def test_strength_zero_leaves_signal_alone():
    _, x, _ = synthetic_ppg(20, FS)
    acc, _ = synthetic_accel(20, FS)
    assert np.array_equal(add_motion_artifact(x, acc, 0), x)


@pytest.mark.parametrize("strength", [0.5, 1.0, 3.0])
def test_artifact_rms_is_the_requested_share_of_the_ppg(strength):
    _, x, _ = synthetic_ppg(30, FS)
    acc, _ = synthetic_accel(30, FS)
    art = add_motion_artifact(x, acc, strength) - x
    assert art.std() == pytest.approx(strength * x.std(), rel=1e-6)


def test_artifact_follows_the_accelerometer_not_the_heart():
    # the artifact must be a linear mix of the three axes, so it is exactly predictable from them
    _, x, _ = synthetic_ppg(30, FS)
    acc, _ = synthetic_accel(30, FS)
    art = add_motion_artifact(x, acc, 1.0) - x
    design = np.vstack([acc, np.ones(acc.shape[1])]).T
    coef, *_ = np.linalg.lstsq(design, art, rcond=None)
    assert np.allclose(design @ coef, art, atol=1e-9)


def test_weak_motion_barely_changes_the_spectrum_estimate():
    _, x, _ = synthetic_ppg(8, FS, 100, noise=0.05, seed=4)
    acc, _ = synthetic_accel(8, FS, 2.0, seed=5)
    clean = spectrum_hr(x, FS)[0]
    weak = spectrum_hr(add_motion_artifact(x, acc, 0.25), FS)[0]
    assert abs(weak - clean) < 2


def test_strong_motion_pulls_the_estimate_onto_a_motion_line():
    _, x, _ = synthetic_ppg(8, FS, 70, noise=0.05, seed=4)
    acc, lines = synthetic_accel(8, FS, 2.0, drift=0.0, noise=0.0, seed=5)
    est = spectrum_hr(add_motion_artifact(x, acc, 4.0), FS)[0]
    assert abs(est - 70) > 10
    assert np.abs(60 * lines(4.0) - est).min() < 3


def test_bad_arguments_raise():
    _, x, _ = synthetic_ppg(10, FS)
    acc, _ = synthetic_accel(10, FS)
    with pytest.raises(ValueError):
        synthetic_accel(0, FS)
    with pytest.raises(ValueError):
        synthetic_accel(10, FS, cadence_hz=0)
    with pytest.raises(ValueError):
        add_motion_artifact(x, acc[:, :-1], 1.0)
    with pytest.raises(ValueError):
        add_motion_artifact(x, acc, -1.0)
