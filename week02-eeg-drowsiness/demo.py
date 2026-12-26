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


# ---------------------------------------------------------------- Day 2
from eeg.filtering import clean, sliding_windows
from eeg.synthetic import add_drift, add_mains

print("\nDay 2, synthetic EEG with added 0.2 Hz drift (60 uV) and 50 Hz hum (20 uV), "
      "20 x 60 s, mean:")
rows = {"true (no artifacts)": [], "dirty": [], "cleaned": []}
for s in range(20):
    _, x = synthetic_eeg(fs=fs, alpha_rms=9.0, seed=s)
    dirty = add_mains(add_drift(x, fs), fs)
    for name, sig in zip(rows, (x, dirty, clean(dirty, fs))):
        f, p = spectrum(sig, fs)
        hum = p[(f >= 49) & (f <= 51)].sum() * (f[1] - f[0])
        rows[name].append((band_powers(sig, fs)["delta"], relative_band_powers(sig, fs)["alpha"] * 100,
                           np.std(sig[3 * fs:-3 * fs]), hum))
for name, vals in rows.items():
    d, a, r, h = np.mean(vals, axis=0)
    print(f"  {name:20s} delta {d:7.1f} uV^2  rel. alpha {a:4.1f} %  RMS {r:5.1f} uV  "
          f"power at 49-51 Hz {h:6.2f} uV^2")

# 60 s recording: 30 s eyes open, then 30 s eyes closed (simulated), cut into 8 s windows
wl, step = 8.0, 1.0
x = np.concatenate([synthetic_eeg(duration=30, fs=fs, alpha_rms=3.0, seed=100)[1],
                    synthetic_eeg(duration=30, fs=fs, alpha_rms=9.0, seed=101)[1]])
dirty = add_mains(add_drift(x, fs), fs)
starts, win_dirty = sliding_windows(dirty, fs, wl, step)
_, win_clean = sliding_windows(clean(dirty, fs), fs, wl, step)
_, win_true = sliding_windows(x, fs, wl, step)
rel = {k: np.array([relative_band_powers(w, fs)["alpha"] * 100 for w in v])
       for k, v in (("true", win_true), ("dirty", win_dirty), ("cleaned", win_clean))}
centers = starts + wl / 2
print(f"\n{len(starts)} windows of {wl:.0f} s every {step:.0f} s; simulated eyes open until 30 s")
for k, v in rel.items():
    open_level, closed_level = v[centers < 30 - wl / 2].mean(), v[centers > 30 + wl / 2].mean()
    half = (open_level + closed_level) / 2
    cross = centers[np.argmax(v > half)]
    print(f"  {k:8s} rel. alpha open {open_level:4.1f} %, closed {closed_level:4.1f} %, "
          f"crosses halfway at window centre {cross:.1f} s")

fig, axes = plt.subplots(3, 1, figsize=(10, 8))
t = np.arange(10 * fs) / fs
axes[0].plot(t, dirty[20 * fs:30 * fs], lw=0.7)
axes[0].set_title("Raw: slow drift and 50 Hz hum on top of EEG")
axes[1].plot(t, clean(dirty, fs)[20 * fs:30 * fs], lw=0.7, label="cleaned")
axes[1].plot(t, x[20 * fs:30 * fs], lw=0.7, alpha=0.6, label="true signal")
axes[1].set_title("After notch + 0.5-40 Hz band-pass")
axes[1].legend(loc="upper right")
for ax in axes[:2]:
    ax.set_xlabel("Time within a 10 s excerpt (s)")
    ax.set_ylabel("uV")
axes[2].plot(centers, rel["true"], label="true signal")
axes[2].plot(centers, rel["dirty"], label="raw (drift + hum)")
axes[2].plot(centers, rel["cleaned"], "--", label="cleaned")
axes[2].axvline(30, color="gray", lw=0.8)
axes[2].set_xlabel("Window centre (s); simulated eyes closed from 30 s")
axes[2].set_ylabel("Relative alpha (%)")
axes[2].legend()
axes[2].set_title("Relative alpha in 8 s sliding windows")
fig.suptitle("Synthetic data: why filtering comes before band power")
fig.tight_layout()
fig.savefig("figures/day2_filtering.png", dpi=150)


# ---------------------------------------------------------------- Day 3
from eeg.artifacts import artifact_mask, clean_window_flags, detect_blinks, detect_muscle
from eeg.synthetic import add_blinks, add_muscle


def make_recording(seed, blinks_per_min, muscle_rms):
    """Eyes-closed synthetic EEG (60 s) + random blinks (120 uV) + two 2 s muscle bursts."""
    rng = np.random.default_rng(1000 + seed)
    _, x = synthetic_eeg(fs=fs, alpha_rms=9.0, seed=seed)
    grid = np.arange(2, 58, 1.5)
    blinks = np.sort(rng.choice(grid, blinks_per_min, replace=False)) + rng.uniform(-0.3, 0.3, blinks_per_min)
    bursts = [(float(b), 2.0) for b in sorted(rng.choice([8, 20, 33, 47], 2, replace=False))]
    return x, add_muscle(add_blinks(x, fs, blinks), fs, bursts, rms=muscle_rms, seed=seed), blinks, bursts


def evaluate(blinks_per_min, muscle_rms, n=20):
    tp = fp = fn = m_tp = m_fp = m_fn = 0
    err_all, err_kept, kept = [], [], []
    example = None
    for s in range(n):
        x, dirty, blinks, bursts = make_recording(s, blinks_per_min, muscle_rms)
        found = detect_blinks(dirty, fs)
        hit = sum(np.any(np.abs(found - b) < 0.15) for b in blinks)
        tp += hit; fn += len(blinks) - hit; fp += len(found) - hit
        starts_m, flags = detect_muscle(dirty, fs)
        truth = np.array([any(min(a + 1, b0 + d) - max(a, b0) >= 0.5 for b0, d in bursts) for a in starts_m])
        m_tp += (flags & truth).sum(); m_fp += (flags & ~truth).sum(); m_fn += (~flags & truth).sum()
        mask = artifact_mask(dirty.size, fs, found, starts_m, flags)
        w_start, w_dirty = sliding_windows(dirty, fs, 8.0, 1.0)
        _, w_true = sliding_windows(x, fs, 8.0, 1.0)
        ok = clean_window_flags(w_start, 8.0, fs, mask)
        err = np.abs([relative_band_powers(a, fs)["alpha"] * 100 - relative_band_powers(b, fs)["alpha"] * 100
                      for a, b in zip(w_dirty, w_true)])
        err_all.append(err); err_kept.append(err[ok]); kept.append(ok.mean())
        if example is None:
            example = (dirty, blinks, bursts, found, starts_m, flags, mask)
    return dict(tp=tp, fn=fn, fp=fp, m_tp=m_tp, m_fn=m_fn, m_fp=m_fp, all=np.concatenate(err_all),
                kept_err=np.concatenate(err_kept), kept=np.mean(kept), example=example)


print("\nDay 3, synthetic eyes-closed EEG, 20 x 60 s, 120 uV blinks, two 2 s muscle bursts:")
print("  Blink and muscle detection (blinks per minute varied; muscle burst 15 uV RMS)")
for rate in (3, 6, 15):
    r = evaluate(rate, 15.0)
    print(f"  {rate:2d} blinks/min: blinks {r['tp']} found of {r['tp'] + r['fn']}, {r['fp']} false alarms; "
          f"muscle windows {r['m_tp']} found of {r['m_tp'] + r['m_fn']}, {r['m_fp']} false alarms")
    print(f"      relative alpha error per 8 s window (percentage points): all windows "
          f"{r['all'].mean():.2f} (worst {r['all'].max():.1f}); clean windows only "
          f"{r['kept_err'].mean():.2f} (worst {r['kept_err'].max():.2f}); {100 * r['kept']:.0f} % of windows kept")
print("  Weaker muscle bursts (6 blinks/min): muscle 1 s windows found")
for rms in (2.0, 4.0, 8.0, 15.0):
    r = evaluate(6, rms)
    print(f"  burst {rms:4.1f} uV RMS: {r['m_tp']} found of {r['m_tp'] + r['m_fn']}, {r['m_fp']} false alarms")

dirty, blinks, bursts, found, starts_m, flags, mask = evaluate(6, 15.0, n=1)["example"]
t = np.arange(dirty.size) / fs
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(t, dirty, lw=0.5)
axes[0].plot(found, dirty[(found * fs).astype(int)], "rv", label="detected blink")
for i, (a, d) in enumerate(bursts):
    axes[0].axvspan(a, a + d, color="orange", alpha=0.25, label="true muscle burst" if i == 0 else None)
for i, (a, f) in enumerate(zip(starts_m, flags)):
    if f:
        axes[0].axvspan(a, a + 1, ymin=0, ymax=0.08, color="purple", label="flagged window")
h, l = axes[0].get_legend_handles_labels()
axes[0].legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="upper right", fontsize=8)
axes[0].set_ylabel("uV")
axes[0].set_title("Synthetic EEG with blinks (6 per minute) and two muscle bursts")
axes[1].fill_between(t, mask, step="mid", color="gray", alpha=0.5)
axes[1].set_yticks([0, 1], ["kept", "rejected"])
axes[1].set_xlabel("Time (s)")
axes[1].set_title("Samples rejected (blink +/- 0.4 s, flagged muscle windows)")
fig.tight_layout()
fig.savefig("figures/day3_artifacts.png", dpi=150)


# ---------------------------------------------------------------- Day 4
from scipy.stats import spearmanr

from eeg.features import FEATURES, feature_series, smooth

DURATION, SMOOTH_N = 600, 30
# My own picture of "alert -> drowsy": theta grows, alpha shrinks, beta shrinks (uV RMS).
# Alert until 240 s, drifting over 120 s, drowsy from 360 s.
def drowsy_recording(seed, alpha_alert=3.0):
    return synthetic_state_eeg(
        DURATION, fs, theta=[(0, 2.0), (240, 2.0), (360, 7.0), (DURATION, 7.0)],
        alpha=[(0, alpha_alert), (240, alpha_alert), (360, 0.67 * alpha_alert), (DURATION, 0.67 * alpha_alert)],
        beta=[(0, 5.0), (240, 5.0), (360, 2.5), (DURATION, 2.5)], seed=seed)

from eeg.synthetic import synthetic_state_eeg

def truth_level(centers):
    """0 = alert, 1 = drowsy, straight line in between (the simulation's own definition)."""
    return np.clip((centers - 240) / 120, 0, 1)

print("\nDay 4, synthetic alert -> drowsy recordings, 600 s, 8 s windows every 1 s")
corr_raw = {name: [] for name in FEATURES}
corr_smooth = {name: [] for name in FEATURES}
noise_raw, noise_smooth, lag_raw, lag_smooth = [], [], [], []
col = FEATURES.index("theta_alpha")
for s in range(20):
    _, x = drowsy_recording(s)
    centers, table = feature_series(x, fs)
    sm = smooth(table, SMOOTH_N)
    level = truth_level(centers)
    for i, name in enumerate(FEATURES):
        corr_raw[name].append(spearmanr(table[:, i], level)[0])
        corr_smooth[name].append(spearmanr(sm[:, i], level)[0])
    alert = centers < 200
    noise_raw.append(table[alert, col].std()); noise_smooth.append(sm[alert & (centers > 40), col].std())
    lo, hi = table[alert, col].mean(), table[centers > 400, col].mean()
    for series, store in ((table[:, col], lag_raw), (sm[:, col], lag_smooth)):
        store.append(centers[np.argmax(series > (lo + hi) / 2)])
print("  Spearman correlation with the simulated drowsiness level (mean of 20 recordings)")
print(f"  {'feature':12s} {'raw':>7s} {'smoothed (30 s)':>16s}")
for name in FEATURES:
    print(f"  {name:12s} {np.mean(corr_raw[name]):7.2f} {np.mean(corr_smooth[name]):16.2f}")
print(f"  theta/alpha in the alert part: spread (std) {np.mean(noise_raw):.3f} raw, "
      f"{np.mean(noise_smooth):.3f} smoothed")
print(f"  theta/alpha first passes halfway between alert and drowsy level at "
      f"{np.mean(lag_raw):.0f} s raw, {np.mean(lag_smooth):.0f} s smoothed "
      f"(the true halfway point is 300 s)")

# Gain: same recording, amplitude halved
_, x = drowsy_recording(0)
c, t1 = feature_series(x, fs); _, t2 = feature_series(0.3 * x, fs)
print("  amplitude x0.3, largest change in any feature over all windows:",
      f"{np.nanmax(np.abs(t1 - t2)):.1e}")

# People differ: same drowsiness change, different alpha size
print("\n  10 simulated people, alert alpha 1.5 to 6 uV RMS (all else equal), theta/alpha:")
alphas = np.linspace(1.5, 6.0, 10)
alert_level, drowsy_level, alert_norm, drowsy_norm = [], [], [], []
for i, a in enumerate(alphas):
    _, x = drowsy_recording(200 + i, alpha_alert=a)
    centers, table = feature_series(x, fs)
    ta = smooth(table, SMOOTH_N)[:, col]
    base = np.median(table[centers < 120, col])
    alert_level.append(ta[(centers > 60) & (centers < 230)].mean()); drowsy_level.append(ta[centers > 420].mean())
    alert_norm.append(alert_level[-1] / base); drowsy_norm.append(drowsy_level[-1] / base)
print(f"  alert level  {min(alert_level):.2f} to {max(alert_level):.2f}; "
      f"drowsy level {min(drowsy_level):.2f} to {max(drowsy_level):.2f}")
print(f"  divided by each person's own first 2 minutes: alert {min(alert_norm):.2f} to {max(alert_norm):.2f}; "
      f"drowsy {min(drowsy_norm):.2f} to {max(drowsy_norm):.2f}")
print(f"  a single threshold on raw theta/alpha: alert max {max(alert_level):.2f} "
      f"{'>' if max(alert_level) > min(drowsy_level) else '<'} drowsy min {min(drowsy_level):.2f}")

# Whole chain with blinks (3 per minute, 120 uV): clean, find blinks, skip windows, smooth
from eeg.artifacts import artifact_mask, clean_window_flags, detect_blinks, detect_muscle
from eeg.filtering import clean
from eeg.synthetic import add_blinks

err_dirty, err_pipe, err_floor, kept, found_total, true_total = [], [], [], [], 0, 0
for s in range(10):
    rng = np.random.default_rng(500 + s)
    _, x = drowsy_recording(300 + s)
    blinks = np.sort(rng.choice(np.arange(5, DURATION - 5, 10.0), 30, replace=False)) + rng.uniform(-3, 3, 30)
    dirty = add_blinks(x, fs, blinks)
    centers, truth_t = feature_series(x, fs)
    ref = smooth(truth_t, SMOOTH_N)[:, col]
    _, dirty_t = feature_series(dirty, fs)
    found = detect_blinks(dirty, fs)
    found_total += sum(np.any(np.abs(found - b) < 0.15) for b in blinks); true_total += len(blinks)
    mask = artifact_mask(dirty.size, fs, found)
    ok = clean_window_flags(centers - 4.0, 8.0, fs, mask)
    _, pipe_t = feature_series(clean(dirty, fs), fs, keep=ok)
    out_dirty, out_pipe = smooth(dirty_t, SMOOTH_N)[:, col], smooth(pipe_t, SMOOTH_N)[:, col]
    valid = ~np.isnan(out_pipe)
    err_dirty.append(np.abs(out_dirty - ref)[valid].mean()); err_pipe.append(np.abs(out_pipe - ref)[valid].mean())
    kept.append(ok.mean())
    # noise floor: no blinks at all, but the same filtering and the same skipped windows
    _, floor_t = feature_series(clean(x, fs), fs, keep=ok)
    err_floor.append(np.abs(smooth(floor_t, SMOOTH_N)[:, col] - ref)[valid].mean())
print(f"\n  With 3 blinks/min (30 per recording, 10 recordings): blinks found {found_total} of {true_total}; "
      f"windows kept {100 * np.mean(kept):.0f} %")
print(f"  mean |smoothed theta/alpha - same without blinks|: raw dirty {np.mean(err_dirty):.3f}, "
      f"after the pipeline {np.mean(err_pipe):.3f}; "
      f"no blinks at all but same filter and skipped windows {np.mean(err_floor):.3f}")

# Figure: one recording, features over time
_, x = drowsy_recording(0)
centers, table = feature_series(x, fs)
sm = smooth(table, SMOOTH_N)
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for name in ("rel_theta", "rel_alpha", "rel_beta"):
    axes[0].plot(centers, 100 * table[:, FEATURES.index(name)], label=name[4:])
axes[0].set_ylabel("Relative power (%)")
axes[0].legend(ncol=3, loc="center left")
axes[0].set_title("Band shares in 8 s windows (synthetic recording, one per second)")
axes[1].plot(centers, table[:, col], lw=0.6, alpha=0.6, label="raw")
axes[1].plot(centers, sm[:, col], lw=2, label="smoothed (last 30 windows)")
axes[1].set_ylabel("theta / alpha"); axes[1].legend(loc="upper left")
axes[2].plot(centers, table[:, FEATURES.index("slow_fast")], lw=0.6, alpha=0.6, label="raw")
axes[2].plot(centers, sm[:, FEATURES.index("slow_fast")], lw=2, label="smoothed")
axes[2].set_ylabel("(theta + alpha) / beta"); axes[2].legend(loc="upper left")
for ax in axes:
    ax.axvspan(240, 360, color="gray", alpha=0.15)
axes[2].set_xlabel("Window centre (s); grey = simulated alert-to-drowsy change")
fig.suptitle("Synthetic EEG: features that follow simulated drowsiness")
fig.tight_layout()
fig.savefig("figures/day4_features.png", dpi=150)


# ---------------------------------------------------------------- Day 5
print("\nDay 5")
import check_public
check_public.main()
