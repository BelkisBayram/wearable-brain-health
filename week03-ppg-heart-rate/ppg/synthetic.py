"""Synthetic PPG (photoplethysmogram): the pulse wave a wrist wearable's green light sensor sees.

Each heartbeat makes a rounded systolic peak followed by a smaller bump (the dicrotic wave, after
the notch). Heart rate can be constant or change over time. Everything here is SIMULATED: the
shapes, sizes and noise levels are my own simple choices, not measured from people.
"""
import numpy as np


def synthetic_ppg(duration=60.0, fs=64, hr_bpm=70.0, hrv=0.03, noise=0.05, wander=0.3, seed=0):
    """Return (time in s, PPG in arbitrary units, true systolic peak times in s).

    hr_bpm: a number, or a function of time in s giving beats per minute.
    hrv: beat-to-beat variation of the interval (standard deviation as a share of the interval).
    noise: standard deviation of white noise; the pulse peak itself has height 1.
    wander: size of a slow 0.25 Hz baseline movement (like breathing) in the same units.
    """
    if duration <= 0 or fs <= 0:
        raise ValueError("duration and fs must be positive")
    rng = np.random.default_rng(seed)
    rate = hr_bpm if callable(hr_bpm) else (lambda t, v=float(hr_bpm): v)
    beats, t = [], 0.4
    while t < duration + 1.0:
        beats.append(t)
        bpm = rate(t)
        if not 20 <= bpm <= 250:
            raise ValueError("heart rate must stay between 20 and 250 bpm")
        t += 60.0 / bpm * (1 + hrv * rng.standard_normal())
    beats = np.array(beats)
    time = np.arange(int(duration * fs)) / fs
    x = np.zeros_like(time)
    for k, tb in enumerate(beats):
        period = (beats[k + 1] - tb) if k + 1 < len(beats) else 60.0 / rate(tb)
        for centre, width, height in ((0.0, 0.09, 1.0), (0.38, 0.12, 0.35)):
            c, s = tb + centre * period, width * period
            lo, hi = np.searchsorted(time, [c - 5 * s, c + 5 * s])
            x[lo:hi] += height * np.exp(-0.5 * ((time[lo:hi] - c) / s) ** 2)
    x += wander * np.sin(2 * np.pi * 0.25 * time + rng.uniform(0, 2 * np.pi))
    x += noise * rng.standard_normal(len(x))
    return time, x, beats[beats < duration]
