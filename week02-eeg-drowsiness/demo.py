import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eeg.bandpower import BANDS, band_powers, relative_band_powers, spectrum
from eeg.synthetic import synthetic_eeg

fs = 250
# Alpha sizes are assumptions chosen to mimic "eyes open" and "eyes closed".
conditions = {"eyes open (simulated)": 3.0, "eyes closed (simulated)": 9.0}

# Day 1: band powers over 20 one-minute synthetic recordings per condition
print("Day 1, synthetic EEG, 20 x 60 s per condition: mean (min to max)")
for label, alpha_rms in conditions.items():
    signals = [synthetic_eeg(fs=fs, alpha_rms=alpha_rms, seed=s)[1] for s in range(20)]
    absolute = np.array([band_powers(x, fs)["alpha"] for x in signals])
    relative = np.array([relative_band_powers(x, fs)["alpha"] for x in signals]) * 100
    print(f"  {label:24s} alpha {absolute.mean():5.1f} uV^2 "
          f"({absolute.min():.1f} to {absolute.max():.1f}), relative alpha "
          f"{relative.mean():4.1f} % ({relative.min():.1f} to {relative.max():.1f})")

# Same recording, electrode gain halved
_, x = synthetic_eeg(fs=fs, alpha_rms=9.0)
print("\nsame recording at half amplitude:")
for name, signal in [("original", x), ("half", 0.5 * x)]:
    print(f"  {name:9s} alpha {band_powers(signal, fs)['alpha']:5.1f} uV^2, "
          f"relative {100 * relative_band_powers(signal, fs)['alpha']:.1f} %")

fig, axes = plt.subplots(3, 1, figsize=(10, 7))
for ax, (label, alpha_rms) in zip(axes, conditions.items()):
    t, x = synthetic_eeg(fs=fs, alpha_rms=alpha_rms)
    ax.plot(t[:5 * fs], x[:5 * fs], lw=0.8)
    ax.set_title(label)
    ax.set_ylabel("uV")
    ax.set_ylim(-50, 50)
    ax.set_xlabel("Time (s)")
    freqs, psd = spectrum(x, fs)
    axes[2].semilogy(freqs, psd, label=label)
for name, (lo, hi) in BANDS.items():
    axes[2].axvline(lo, color="gray", lw=0.6)
    axes[2].text((lo + hi) / 2, 0.02, name, ha="center",
                 transform=axes[2].get_xaxis_transform())
axes[2].set_xlim(0, 30)
axes[2].set_ylim(0.1, None)
axes[2].set_xlabel("Frequency (Hz)")
axes[2].set_ylabel("PSD (uV^2/Hz)")
axes[2].legend()
fig.suptitle("Synthetic EEG: more alpha shows as a peak near 10 Hz")
fig.tight_layout()
fig.savefig("figures/day1_bandpower.png", dpi=150)
