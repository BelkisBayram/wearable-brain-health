import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hrv.artifacts import correct_beats
from hrv.ecg import detect_r_peaks, oscillating_beats, synthetic_ecg
from hrv.frequency_domain import BANDS, frequency_domain_hrv, rr_spectrum
from hrv.time_domain import rr_intervals, time_domain_hrv

fs = 250

# Day 1: R-peak detection
t, x, truth = synthetic_ecg(fs=fs)
peaks = detect_r_peaks(x, fs)
print(f"true beats: {truth.size}, detected: {peaks.size}")

plt.figure(figsize=(10, 3))
plt.plot(t, x, lw=0.8, label="synthetic ECG")
plt.plot(t[peaks], x[peaks], "rv", label="detected R peaks")
plt.xlim(0, 10)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (a.u.)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig("figures/day1_rpeaks.png", dpi=150)
plt.close()

# Day 2: time-domain HRV on 5-minute synthetic recordings
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, sharey=True)
for ax, (label, hrv_std) in zip(axes, [("low variability", 0.015),
                                       ("high variability", 0.06)]):
    _, x, truth = synthetic_ecg(duration=300, fs=fs, hrv_std=hrv_std)
    detected = detect_r_peaks(x, fs) / fs
    print(f"\n{label} (synthetic, 5 min): {truth.size} beats, {detected.size} detected")
    ref = time_domain_hrv(rr_intervals(truth))
    found = time_domain_hrv(rr_intervals(detected))
    for name in ref:
        print(f"  {name:8s} true {ref[name]:6.1f}   from detected peaks {found[name]:6.1f}")
    ax.plot(detected[1:], rr_intervals(detected), lw=0.8)
    ax.set_title(f"{label}: SDNN {found['sdnn']:.1f} ms, RMSSD {found['rmssd']:.1f} ms")
    ax.set_ylabel("RR (ms)")
axes[-1].set_xlabel("Time (s)")
fig.suptitle("RR intervals from synthetic ECG")
fig.tight_layout()
fig.savefig("figures/day2_rr.png", dpi=150)

# Day 2: how much does extra noise disturb the metrics? (worst case of 10 recordings)
print("\nnoise sweep, synthetic: largest |detected - true| over 10 x 5 min")
for noise in (0.05, 0.10, 0.15):
    worst = {"sdnn": 0.0, "rmssd": 0.0, "pnn50": 0.0}
    for seed in range(10):
        _, x, truth = synthetic_ecg(duration=300, fs=fs, noise=noise, seed=seed)
        found = time_domain_hrv(rr_intervals(detect_r_peaks(x, fs) / fs))
        ref = time_domain_hrv(rr_intervals(truth))
        for name in worst:
            worst[name] = max(worst[name], abs(found[name] - ref[name]))
    print(f"  noise {noise:.2f}: " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()))

# Day 3: LF and HF power from ECG with rhythm oscillations of known size
print("\nfrequency domain, synthetic ECG, 5 min (power in ms^2)")
cases = [("strong HF", dict(lf_ms=20, hf_ms=40)),
         ("strong LF", dict(lf_ms=40, hf_ms=15)),
         ("slow breathing", dict(lf_ms=0, hf_ms=40, hf_hz=0.1))]
fig, axes = plt.subplots(len(cases), 1, figsize=(10, 7), sharex=True, sharey=True)
for ax, (label, params) in zip(axes, cases):
    _, x, _ = synthetic_ecg(duration=300, fs=fs, beat_times=oscillating_beats(**params))
    detected = detect_r_peaks(x, fs) / fs
    m = frequency_domain_hrv(detected)
    put_lf, put_hf = params["lf_ms"] ** 2 / 2, params["hf_ms"] ** 2 / 2
    if params.get("hf_hz", 0.25) < 0.15:  # the breathing sine now sits in the LF band
        put_lf, put_hf = put_lf + put_hf, 0.0
    print(f"  {label:15s} LF put in {put_lf:5.0f} measured {m['lf']:6.1f} | "
          f"HF put in {put_hf:5.0f} measured {m['hf']:6.1f} | LF/HF {m['lf_hf']:.2f}")
    freqs, psd = rr_spectrum(detected)
    ax.plot(freqs, psd, lw=1)
    for (name, (low, high)), color in zip(BANDS.items(), ("tab:orange", "tab:green")):
        ax.axvspan(low, high, alpha=0.15, color=color, label=name.upper() + " band")
    ax.set_title(f"{label}: LF {m['lf']:.0f} ms², HF {m['hf']:.0f} ms²")
    ax.set_ylabel("PSD (ms²/Hz)")
axes[0].legend(loc="upper right")
axes[-1].set_xlim(0, 0.5)
axes[-1].set_xlabel("Frequency (Hz)")
fig.suptitle("RR spectrum from synthetic ECG")
fig.tight_layout()
fig.savefig("figures/day3_spectrum.png", dpi=150)

# Day 4: damage an ECG (ectopic, lost and false beats), then repair the beat list
def damaged_recording(seed):
    """Return (clean beat times, time, damaged ECG, peaks detected in it)."""
    rng = np.random.default_rng(seed)
    clean = oscillating_beats(lf_ms=30, hf_ms=30)
    # 12 well separated beats: 4 ectopic, 4 lost, 4 followed by a motion spike
    chosen = rng.permutation(np.arange(10, clean.size - 10, 8))[:12]
    early, lost, spiked = chosen[:4], chosen[4:8], chosen[8:]
    beats = clean.copy()
    beats[early] -= 0.3 * (clean[early] - clean[early - 1])
    t, x, placed = synthetic_ecg(duration=300, fs=fs, beat_times=beats, seed=seed)
    for b in placed[lost]:  # electrode loses contact: only a little noise is left
        gap = (t > b - 0.25) & (t < b + 0.4)
        x[gap] = rng.normal(0.0, 0.05, gap.sum())
    for b in placed[spiked]:  # sharp motion artifact between two beats
        x += 1.2 * np.exp(-0.5 * ((t - b - 0.45) / 0.012) ** 2)
    return clean, t, x, detect_r_peaks(x, fs)


def hrv_values(beat_times):
    return {**time_domain_hrv(rr_intervals(beat_times)),
            **frequency_domain_hrv(beat_times)}


keys = ["sdnn", "rmssd", "pnn50", "lf", "hf"]
clean, t, x, peaks = damaged_recording(seed=0)
fixed, repairs = correct_beats(peaks / fs)
count = {k: sum(kind == k for _, kind in repairs)
         for k in ("ectopic", "missed", "extra", "unresolved")}
print("\nartifacts, synthetic ECG, 5 min, 4 ectopic + 4 lost + 4 false beats")
print("  repairs:", count)
for label, beat_times in [("clean", clean), ("damaged", peaks / fs), ("repaired", fixed)]:
    values = hrv_values(beat_times)
    print(f"  {label:9s} " + ", ".join(f"{k} {values[k]:.1f}" for k in keys))

worst = {"damaged": dict.fromkeys(keys, 0.0), "repaired": dict.fromkeys(keys, 0.0)}
for seed in range(20):
    clean_s, _, _, peaks_s = damaged_recording(seed)
    ref = hrv_values(clean_s)
    for label, beat_times in [("damaged", peaks_s / fs),
                              ("repaired", correct_beats(peaks_s / fs)[0])]:
        values = hrv_values(beat_times)
        for k in keys:
            worst[label][k] = max(worst[label][k], abs(values[k] - ref[k]))
print("  largest |value - clean| over 20 damaged recordings")
for label, errors in worst.items():
    print(f"    {label:9s} " + ", ".join(f"{k} {v:.1f}" for k, v in errors.items()))

# Day 4: does the rule touch healthy beats? (no artifacts added here)
print("  false alarms on clean recordings, random RR, 20 x 5 min per case")
for hrv_std in (0.015, 0.04, 0.06, 0.08):
    changed = flagged = total = 0
    for seed in range(20):
        _, _, truth = synthetic_ecg(duration=300, fs=fs, hrv_std=hrv_std, seed=seed)
        _, found = correct_beats(truth)
        changed += sum(kind != "unresolved" for _, kind in found)
        flagged += sum(kind == "unresolved" for _, kind in found)
        total += truth.size
    print(f"    RR std {hrv_std * 1000:.0f} ms: changed {100 * changed / total:.2f}%, "
          f"flagged only {100 * flagged / total:.2f}% of {total} beats")

fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, sharey=True)
for ax, (label, beat_times) in zip(axes, [("damaged", peaks / fs), ("repaired", fixed)]):
    values = hrv_values(beat_times)
    ax.plot(beat_times[1:], rr_intervals(beat_times), lw=0.8)
    ax.set_title(f"{label}: RMSSD {values['rmssd']:.1f} ms, "
                 f"HF {values['hf']:.0f} ms²")
    ax.set_ylabel("RR (ms)")
for time, kind in repairs:
    axes[0].axvline(time, color={"ectopic": "tab:red", "missed": "tab:purple",
                                 "extra": "tab:orange"}.get(kind, "gray"),
                    alpha=0.35, lw=2)
for kind, color in [("ectopic", "tab:red"), ("missed", "tab:purple"), ("extra", "tab:orange")]:
    axes[0].plot([], [], color=color, alpha=0.35, lw=2, label=kind)
axes[0].legend(loc="upper right", ncol=3, fontsize=8)
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Artifact repair on synthetic ECG")
fig.tight_layout()
fig.savefig("figures/day4_artifacts.png", dpi=150)
