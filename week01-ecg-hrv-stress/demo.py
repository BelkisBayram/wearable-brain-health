import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
