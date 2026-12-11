import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hrv.ecg import detect_r_peaks, synthetic_ecg

fs = 250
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
