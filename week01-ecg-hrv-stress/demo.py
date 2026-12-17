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

# Day 5: validation on a real, public recording (MIT-BIH record 100, 30 min, 360 Hz)
from hrv.physionet import load_record
from hrv.validation import beat_scores, match_beats

try:
    ecg, fs_real, ref, symbols = load_record()
except Exception as error:  # no network: skip, never replace it with made-up numbers
    print(f"\nDay 5 skipped, public recording could not be loaded: {error}")
else:
    detected = detect_r_peaks(ecg, fs_real) / fs_real
    scores = beat_scores(ref, detected)
    pairs, _, _ = match_beats(ref, detected)
    offset_ms = (pairs[:, 1] - pairs[:, 0]) * 1000
    repaired, repairs_real = correct_beats(detected)
    after = beat_scores(ref, repaired)
    print(f"\nreal data: MIT-BIH record 100, {ecg.size / fs_real / 60:.1f} min, {fs_real} Hz, "
          f"{scores['true_beats']} annotated beats ({(symbols != 'N').sum()} not normal)")
    print(f"  detector: found {scores['tp']}, missed {scores['missed']}, extra {scores['extra']}, "
          f"sensitivity {100 * scores['sensitivity']:.2f}%, precision {100 * scores['precision']:.2f}%")
    print(f"  timing offset vs annotation: mean {offset_ms.mean():.2f} ms, "
          f"std {offset_ms.std():.2f} ms, largest {np.abs(offset_ms).max():.1f} ms")
    near_ectopic = sum(np.min(np.abs(ref[symbols != "N"] - t)) < 1.0 for t, _ in repairs_real)
    print(f"  Day 4 repair changed/flagged {len(repairs_real)} beats; "
          f"{near_ectopic} of them lie within 1 s of an annotated non-normal beat")

    # Reference "NN" intervals: both beats annotated normal ('N'), as clinical HRV requires.
    nn_ok = (symbols[1:] == "N") & (symbols[:-1] == "N")
    rr_ref = np.diff(ref) * 1000
    window_s = 300
    rows = []
    for w in range(int(ecg.size / fs_real // window_s)):
        lo, hi = w * window_s, (w + 1) * window_s
        pick = lambda b: b[(b >= lo) & (b < hi)]
        nn = time_domain_hrv(rr_ref[nn_ok & (ref[1:] >= lo) & (ref[1:] < hi)])
        every = hrv_values(pick(ref))          # all annotated beats, ectopic ones included
        found = hrv_values(pick(detected))     # detected beats, no repair
        fixed_w = hrv_values(pick(repaired))   # detected beats after Day 4 repair
        rows.append((w, nn, every, found, fixed_w))
    print("  5-min windows, RMSSD (ms) and HF (ms^2):")
    print("   win | NN-only ref RMSSD | all-beats ref RMSSD | detected RMSSD | repaired RMSSD"
          " | all-beats ref HF | detected HF | repaired HF")
    for w, nn, every, found, fixed_w in rows:
        print(f"   {w + 1:3d} | {nn['rmssd']:17.1f} | {every['rmssd']:19.1f} | "
              f"{found['rmssd']:14.1f} | {fixed_w['rmssd']:14.1f} | {every['hf']:16.0f} | "
              f"{found['hf']:11.0f} | {fixed_w['hf']:11.0f}")
    err_det = max(abs(r[3]["rmssd"] - r[2]["rmssd"]) for r in rows)
    err_fix = max(abs(r[4]["rmssd"] - r[1]["rmssd"]) for r in rows)
    print(f"  largest RMSSD gap: detected vs all-beats ref {err_det:.2f} ms; "
          f"repaired vs NN-only ref {err_fix:.2f} ms")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    start = 183.0
    sel = slice(int(start * fs_real), int((start + 10) * fs_real))
    axes[0].plot(np.arange(ecg.size)[sel] / fs_real, ecg[sel], lw=0.8, label="MIT-BIH 100 (real)")
    for beats, style, label in [(ref, "g^", "annotated beat"), (detected, "rv", "detected R peak")]:
        inside = beats[(beats >= start) & (beats < start + 10)]
        axes[0].plot(inside, ecg[(inside * fs_real).astype(int)], style, label=label, ms=6)
    odd = ref[(symbols != "N") & (ref >= start) & (ref < start + 10)]
    for o in odd:
        axes[0].axvline(o, color="tab:red", alpha=0.25, lw=6)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("ECG (mV)")
    axes[0].set_title("Real ECG: detection (red shading = annotated premature beat)")
    axes[0].set_ylim(top=1.4)
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    x_pos = np.arange(len(rows)); width = 0.27
    axes[1].bar(x_pos - width, [r[1]["rmssd"] for r in rows], width, label="NN-only reference")
    axes[1].bar(x_pos, [r[3]["rmssd"] for r in rows], width, label="detected, no repair")
    axes[1].bar(x_pos + width, [r[4]["rmssd"] for r in rows], width, label="detected + Day 4 repair")
    axes[1].set_xticks(x_pos, [f"min {5 * w}-{5 * w + 5}" for w in x_pos])
    axes[1].set_ylabel("RMSSD (ms)")
    axes[1].set_title("Premature beats inflate RMSSD; repair brings it back toward the NN-only value")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/day5_real_ecg.png", dpi=150)

# Day 6: rest vs. stress on SYNTHETIC people, always tested on a person not used in training
from hrv.stress import (FEATURES, leave_one_person_out, per_person_accuracy,
                        simulate_dataset)

X, y, person, base = simulate_dataset()
print(f"\nrest vs. stress, synthetic: {np.unique(person).size} people, {y.size} windows "
      "of 3 min, leave-one-person-out (chance 50%)")
hr = [FEATURES.index("mean_hr")]
results = {}
for label, features in [("heart rate only", X[:, hr]),
                        ("all 6 features", X),
                        ("heart rate only, vs own rest", (X - base)[:, hr]),
                        ("all 6 features, vs own rest", X - base)]:
    accuracy = per_person_accuracy(y, leave_one_person_out(features, y, person), person)
    results[label] = accuracy
    print(f"  {label:29s} accuracy {100 * accuracy.mean():.1f}%, "
          f"worst person {100 * accuracy.min():.1f}%, "
          f"people below 75%: {(accuracy < 0.75).sum()}")

print("  how much the average moves with another simulated group (seeds 1-5)")
spread = {label: [] for label in results}
for seed in range(1, 6):
    X_s, y_s, person_s, base_s = simulate_dataset(seed=seed)
    for label, features in [("heart rate only", X_s[:, hr]),
                            ("all 6 features", X_s),
                            ("heart rate only, vs own rest", (X_s - base_s)[:, hr]),
                            ("all 6 features, vs own rest", X_s - base_s)]:
        spread[label].append(100 * np.mean(leave_one_person_out(features, y_s, person_s) == y_s))
for label, values in spread.items():
    print(f"  {label:29s} {min(values):.1f}% to {max(values):.1f}%")
gain = np.subtract(spread["all 6 features, vs own rest"], spread["all 6 features"])
extra = np.subtract(spread["all 6 features, vs own rest"], spread["heart rate only, vs own rest"])
print(f"  same group, own-rest gain (6 features): {gain.min():.1f} to {gain.max():.1f} points; "
      f"6 features minus HR only (own rest): {extra.min():.1f} to {extra.max():.1f} points")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
i, j = FEATURES.index("mean_hr"), FEATURES.index("log_rmssd")
for ax, values, title, names in [
        (axes[0], X, "Raw values", ("Mean HR (bpm)", "ln RMSSD")),
        (axes[1], X - base, "Change from own rest", ("Δ Mean HR (bpm)", "Δ ln RMSSD"))]:
    for cls, color, marker, name in [(0, "tab:blue", "o", "rest"),
                                     (1, "tab:red", "^", "stress")]:
        ax.scatter(values[y == cls, i], values[y == cls, j], c=color, marker=marker,
                   s=18, alpha=0.6, label=name)
    ax.set_title(title); ax.set_xlabel(names[0]); ax.set_ylabel(names[1])
axes[0].legend(fontsize=8)
means = [100 * a.mean() for a in results.values()]
bars = axes[2].barh(["HR", "6 features", "HR, own rest", "6 features,\nown rest"], means)
axes[2].bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
axes[2].axvline(50, color="gray", ls="--", lw=1)
axes[2].invert_yaxis(); axes[2].set_xlim(0, 112)
axes[2].set_title("Accuracy on unseen people")
fig.suptitle("Rest vs. stress on SYNTHETIC data")
fig.tight_layout()
fig.savefig("figures/day6_stress.png", dpi=150)

# Day 7: the C streaming version (one sample at a time, fixed memory)
from hrv.streaming import COMPILER, library, run_stream

if COMPILER is None:
    print("\nDay 7 skipped: no C compiler")
else:
    print(f"\nstreaming C detector: state is {library().hrv_state_size()} bytes")
    print("  synthetic, 10 x 5 min per noise level (beats after the 2 s warm-up)")
    sweep = []
    for noise in (0.05, 0.10, 0.15, 0.20, 0.30):
        missed = extra = total = 0
        worst = {"streaming": 0.0, "offline": 0.0}
        for seed in range(10):
            _, x, truth = synthetic_ecg(duration=300, fs=fs, noise=noise, seed=seed)
            peaks_c, _, values = run_stream(x, fs)
            late = truth[truth >= 2]
            score = beat_scores(late, peaks_c[peaks_c >= 2 * fs] / fs)
            missed, extra, total = missed + score["missed"], extra + score["extra"], total + late.size
            worst["streaming"] = max(worst["streaming"], abs(
                values["rmssd"] - time_domain_hrv(rr_intervals(late))["rmssd"]))
            worst["offline"] = max(worst["offline"], abs(
                time_domain_hrv(rr_intervals(detect_r_peaks(x, fs) / fs))["rmssd"]
                - time_domain_hrv(rr_intervals(truth))["rmssd"]))
        sweep.append((noise, 100 * missed / total, 100 * extra / total))
        print(f"  noise {noise:.2f}: missed {missed}, extra {extra} of {total} beats; largest RMSSD "
              f"error {worst['streaming']:.1f} ms streaming, {worst['offline']:.1f} ms offline")

    try:
        ecg, fs_real, ref, symbols = load_record()
    except Exception as error:
        print(f"  real-data check skipped: {error}")
    else:
        peaks_c, reported, values = run_stream(ecg, fs_real)
        times = peaks_c / fs_real
        whole, late = beat_scores(ref, times), beat_scores(ref[ref >= 2], times[times >= 2])
        pairs, _, _ = match_beats(ref, times)
        offset_ms = (pairs[:, 1] - pairs[:, 0]) * 1000
        delay_ms = (reported - peaks_c) / fs_real * 1000
        print(f"  real data, record 100: found {whole['tp']} of {whole['true_beats']} "
              f"({whole['missed']} missed, {whole['extra']} extra); after warm-up {late['missed']} missed")
        print(f"    peak position vs annotation: mean {offset_ms.mean():.1f} ms, "
              f"std {offset_ms.std():.1f} ms, largest {np.abs(offset_ms).max():.1f} ms")
        print(f"    a beat is reported {np.median(delay_ms):.0f} ms after it (median), "
              f"largest {delay_ms.max():.0f} ms")

        # NN-only reference for the whole record
        nn_ok = (symbols[1:] == "N") & (symbols[:-1] == "N")
        rr_ref = np.diff(ref) * 1000
        steps = np.diff(rr_ref)[nn_ok[1:] & nn_ok[:-1]]
        rows = {"NN-only reference": {
            "mean_hr": 60000 / rr_ref[nn_ok].mean(), "sdnn": rr_ref[nn_ok].std(ddof=1),
            "rmssd": np.sqrt(np.mean(steps ** 2)), "pnn50": 100 * np.mean(np.abs(steps) > 50.001)}}
        offline = detect_r_peaks(ecg, fs_real) / fs_real
        rows["offline, no repair"] = time_domain_hrv(rr_intervals(offline))
        rows["offline + Day 4 repair"] = time_domain_hrv(rr_intervals(correct_beats(offline)[0]))
        rows["streaming C"] = values
        for label, row in rows.items():
            print(f"    {label:23s} HR {row['mean_hr']:.1f}, SDNN {row['sdnn']:.1f}, "
                  f"RMSSD {row['rmssd']:.1f}, pNN50 {row['pnn50']:.1f}")
        print(f"    streaming gate rejected {values['rejected']} of "
              f"{values['rejected'] + values['intervals']} intervals")

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        start, length = 183.0, 10.0
        sel = slice(int(start * fs_real), int((start + length) * fs_real))
        axes[0].plot(np.arange(ecg.size)[sel] / fs_real, ecg[sel], lw=0.8, label="MIT-BIH 100 (real)")
        inside = peaks_c[(times >= start) & (times < start + length)]
        axes[0].plot(inside / fs_real, np.full(inside.size, 1.15), "rv",
                     label="time of beat found sample by sample (C)")
        axes[0].set_ylim(top=1.7); axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("ECG (mV)")
        axes[0].legend(loc="upper right", fontsize=8, ncol=2)
        axes[1].bar(list(rows), [row["rmssd"] for row in rows.values()])
        axes[1].bar_label(axes[1].containers[0], fmt="%.1f", fontsize=8)
        axes[1].set_ylim(0, 75); axes[1].set_ylabel("RMSSD (ms)")
        axes[1].set_title("Real record, all 30 min")
        noise, missed_pct, extra_pct = zip(*sweep)
        axes[2].plot(noise, missed_pct, "o-", label="missed")
        axes[2].plot(noise, extra_pct, "s-", label="extra (false)")
        axes[2].set_xlabel("Noise std (R wave = 1), synthetic ECG")
        axes[2].set_ylabel("% of true beats"); axes[2].set_title("Where the streaming detector breaks")
        axes[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("figures/day7_streaming.png", dpi=150)
