"""Simulated arm motion: a 3-axis accelerometer and the motion artifact it leaves in a PPG.

Everything here is SIMULATED. The motion model (arm swing at half the step rate, plus the step
rate and its 2nd harmonic, slowly drifting) and the way it leaks into the PPG (a fixed mix of the
three axes) are my own simple assumptions, not measured from people.
"""
import numpy as np

# (frequency as a multiple of the step rate, relative size): arm swing, step impact, 2nd harmonic
_LINES = ((0.5, 1.0), (1.0, 0.6), (2.0, 0.25))


def synthetic_accel(duration=60.0, fs=64, cadence_hz=1.8, drift=0.05, noise=0.05, seed=0):
    """Return (acc, lines): acc has shape (3, N) in arbitrary units (rms about 1 per axis);
    lines is a function of time giving the three motion frequencies (Hz) at that time.

    cadence_hz: step rate, 1.2 (slow walk) to 3 (fast run). The arm swings at half of it.
    drift: slow random change of the step rate, as a share of it (standard deviation).
    """
    if duration <= 0 or fs <= 0 or cadence_hz <= 0:
        raise ValueError("duration, fs and cadence_hz must be positive")
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    time = np.arange(n) / fs
    # slowly wandering step rate: smooth random walk, 1 knot every 5 s
    knots = np.arange(0, duration + 5, 5.0)
    wander = 1 + drift * np.cumsum(rng.standard_normal(len(knots))) / np.sqrt(np.arange(1, len(knots) + 1))
    cad = np.interp(time, knots, cadence_hz * wander)
    phase0 = 2 * np.pi * np.cumsum(cad) / fs
    acc = np.zeros((3, n))
    for axis in range(3):
        for mult, size in _LINES:
            acc[axis] += size * rng.uniform(0.5, 1.5) * np.sin(mult * phase0 + rng.uniform(0, 2 * np.pi))
        acc[axis] += noise * rng.standard_normal(n)
        acc[axis] /= acc[axis].std()
    lines = lambda t: np.array([m * np.interp(t, time, cad) for m, _ in _LINES])
    return acc, lines


def add_motion_artifact(ppg, acc, strength, seed=0):
    """Return ppg + artifact. The artifact is a fixed random mix of the 3 accelerometer axes,
    scaled so its rms is `strength` times the rms of the PPG itself (strength 1 = as big as the
    pulse). strength 0 returns the PPG unchanged."""
    ppg = np.asarray(ppg, dtype=float)
    if acc.shape != (3, len(ppg)):
        raise ValueError("acc must have shape (3, len(ppg))")
    if strength < 0:
        raise ValueError("strength must be >= 0")
    if strength == 0:
        return ppg.copy()
    w = np.random.default_rng(seed).uniform(-1, 1, 3)
    art = w @ acc
    art = art - art.mean()
    art *= strength * (ppg - ppg.mean()).std() / art.std()
    return ppg + art
