"""Simulated people for the Day 6 and Day 7 tests. ALL SYNTHETIC: every range is my assumption."""
import numpy as np

from .synthetic import synthetic_state_eeg


def simulated_person(rng, fs, total, drowsy_from, seed):
    """One person: own EEG sizes (uV RMS) and own amount of change when drowsy.
    Returns (signal, theta growth factor)."""
    theta, alpha, beta = rng.uniform(1.5, 3), rng.uniform(1.5, 6), rng.uniform(3, 6)
    g_theta, g_alpha, g_beta = rng.uniform(1.2, 3.5), rng.uniform(0.5, 1.3), rng.uniform(0.4, 0.9)
    bg = rng.uniform(6, 10)

    def knot(a, g):
        return [(0, a), (drowsy_from, a), (drowsy_from + 0.01, a * g), (total, a * g)]
    _, x = synthetic_state_eeg(total, fs, knot(theta, g_theta), knot(alpha, g_alpha),
                               knot(beta, g_beta), background_rms=bg, seed=seed)
    return x, g_theta
