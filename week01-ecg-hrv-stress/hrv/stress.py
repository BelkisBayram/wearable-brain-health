"""Rest vs. stress classification from HRV features, on simulated people.

The data here is SYNTHETIC: how stress changes the heart rhythm is written into
simulate_person() as an assumption. Scores only say how well the pipeline recovers
that assumption, not how well stress can be detected in real people.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hrv.artifacts import correct_beats
from hrv.ecg import detect_r_peaks, synthetic_ecg
from hrv.frequency_domain import frequency_domain_hrv
from hrv.time_domain import rr_intervals, time_domain_hrv

FEATURES = ("mean_hr", "log_sdnn", "log_rmssd", "pnn50", "log_lf", "log_hf")


def hrv_features(r_times):
    """Feature vector (order of FEATURES) from R-peak times in seconds."""
    beats, _ = correct_beats(r_times)
    values = {**time_domain_hrv(rr_intervals(beats)), **frequency_domain_hrv(beats)}
    for name in ("sdnn", "rmssd", "lf", "hf"):
        values["log_" + name] = np.log(values[name])  # these are strongly skewed
    return np.array([values[name] for name in FEATURES])


def simulate_beats(rng, mean_hr, lf_ms, hf_ms, breath_hz, duration):
    """Beat times (s): two rhythm oscillations plus random beat-to-beat jitter."""
    beats, now = [], 0.5
    phase_lf, phase_hf = rng.uniform(0, 2 * np.pi, 2)
    while now < duration - 0.5:
        beats.append(now)
        swing = (lf_ms * np.sin(2 * np.pi * 0.1 * now + phase_lf)
                 + hf_ms * np.sin(2 * np.pi * breath_hz * now + phase_hf)
                 + rng.normal(0.0, 0.4 * hf_ms))
        now += 60.0 / mean_hr + swing / 1000.0
    return np.array(beats)


def draw_person(rng):
    """Resting values of one person and how strongly that person reacts to stress."""
    return {"hr": rng.normal(70, 8),
            "lf": 30 * rng.lognormal(0, 0.35),
            "hf": 30 * rng.lognormal(0, 0.40),
            "hr_rise": rng.normal(9, 5),                  # assumed: heart speeds up
            "hf_factor": rng.lognormal(np.log(0.65), 0.25),  # assumed: vagal part drops
            "lf_factor": rng.lognormal(0, 0.25)}          # assumed: no clear direction


def simulate_window(rng, person, stressed, duration=180.0, fs=250):
    """One recording -> synthetic ECG -> detected R peaks -> features."""
    hr = person["hr"] + (person["hr_rise"] if stressed else 0.0) + rng.normal(0, 3)
    lf = person["lf"] * (person["lf_factor"] if stressed else 1.0) * rng.lognormal(0, 0.2)
    hf = person["hf"] * (person["hf_factor"] if stressed else 1.0) * rng.lognormal(0, 0.2)
    breath = rng.uniform(0.22, 0.35) if stressed else rng.uniform(0.20, 0.30)
    beats = simulate_beats(rng, hr, lf, hf, breath, duration)
    _, x, _ = synthetic_ecg(duration=duration, fs=fs, beat_times=beats,
                            seed=int(rng.integers(1_000_000_000)))
    return hrv_features(detect_r_peaks(x, fs) / fs)


def simulate_dataset(n_people=24, windows=4, seed=0):
    """Return (X, y, person ids, baseline). y is 1 for stress.

    baseline[i] comes from one extra rest recording of the person in row i. It is
    never used as a training or test sample.
    """
    rng = np.random.default_rng(seed)
    X, y, groups, baseline = [], [], [], []
    for p in range(n_people):
        person = draw_person(rng)
        calibration = simulate_window(rng, person, stressed=False)
        for stressed in (0, 1):
            for _ in range(windows):
                X.append(simulate_window(rng, person, stressed))
                y.append(stressed)
                groups.append(p)
                baseline.append(calibration)
    return np.array(X), np.array(y), np.array(groups), np.array(baseline)


def make_model():
    """Scaling is inside the pipeline, so it is learned from training people only."""
    return make_pipeline(StandardScaler(), LogisticRegression())


def leave_one_person_out(X, y, groups):
    """Predict every row with a model that never saw that person."""
    predicted = np.empty_like(y)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        predicted[test] = make_model().fit(X[train], y[train]).predict(X[test])
    return predicted


def per_person_accuracy(y, predicted, groups):
    return np.array([np.mean(predicted[groups == g] == y[groups == g])
                     for g in np.unique(groups)])
