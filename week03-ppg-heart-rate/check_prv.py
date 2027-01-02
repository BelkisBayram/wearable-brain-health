"""Day 6: pulse rate variability from PPG vs heart rate variability from ECG, on REAL recordings (BIDMC).

Uses the same 10 recordings as Day 5 (downloads them if missing). The ECG (lead II) and the fingertip PPG
share one clock. If the download is blocked the script says so and stops; it fakes nothing.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from check_public import IDS, fetch
from ppg.bidmc import load_ecg_ppg
from ppg.peaks import detect_pulse_peaks
from ppg.prv import beat_intervals, detect_r_peaks, drop_disagreeing, estimate_delay, pair_beats, segment_metrics


def analyse(sp):
    fs, ppg, ecg = load_ecg_ppg(sp)
    r = detect_r_peaks(ecg, fs)
    p = detect_pulse_peaks(ppg, fs)
    delay = estimate_delay(r, p)
    pt = pair_beats(r, p, delay)
    iv = beat_intervals(r, pt)
    pat = (pt - r)[iv["k"]]
    return {"r": r, "pt": pt, "iv": iv, "pat": pat, "segs": segment_metrics(iv), "segs_clean": segment_metrics(drop_disagreeing(iv)), "n_r": len(r), "delay": delay}


def main():
    res = {}
    for i in IDS:
        try:
            sp, _ = fetch(i)
        except Exception as e:
            print(f"Download failed ({type(e).__name__}: {e}). No real-data result produced.")
            sys.exit(1)
        res[i] = analyse(sp)
    print(f"{'Rec':>4} {'R peaks':>7} {'kept':>5} {'delay (ms)':>10} {'PAT sd (ms)':>11} {'|pp-rr| mean (ms)':>17} {'segs':>4}")
    for i, a in res.items():
        d = np.abs(a["iv"]["pp"] - a["iv"]["rr"])
        print(f"{i:>4} {a['n_r']:7d} {len(d):5d} {1000*a['delay']:10.0f} {1000*a['pat'].std():11.1f} "
              f"{d.mean():17.1f} {len(a['segs']):4d}")
    iv_d = np.concatenate([a["iv"]["pp"] - a["iv"]["rr"] for a in res.values()])
    pat_sd = np.array([a["pat"].std() * 1000 for a in res.values()])
    print(f"\nBeat level, all recordings: {len(iv_d)} intervals; PPG interval minus ECG interval: "
          f"mean {iv_d.mean():.2f} ms, sd {iv_d.std():.1f} ms, median |diff| {np.median(np.abs(iv_d)):.1f} ms, "
          f"share above 50 ms {100*np.mean(np.abs(iv_d)>50):.1f} %, above 100 ms {100*np.mean(np.abs(iv_d)>100):.1f} %")
    print(f"Delay (R peak to pulse peak) sd per recording in ms: median {np.median(pat_sd):.1f} (range {pat_sd.min():.1f} to {pat_sd.max():.1f})")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for row, (name, keyname) in enumerate((("all matched beats", "segs"), ("PPG-ECG gap <= 50 ms (oracle cleaning)", "segs_clean"))):
        seg = [s for a in res.values() for s in a[keyname]]
        print(f"\n{name}: {len(seg)} segments of 60 s (at least 30 intervals each)")
        for j, (key, unit) in enumerate((("mean_hr", "bpm"), ("sdnn", "ms"), ("rmssd", "ms"))):
            e = np.array([s["ecg"][key] for s in seg])
            p = np.array([s["ppg"][key] for s in seg])
            ok = np.isfinite(e) & np.isfinite(p)
            e, p = e[ok], p[ok]
            r_ = np.corrcoef(e, p)[0, 1]
            rho = spearmanr(e, p)[0]
            bias, sd = np.mean(p - e), np.std(p - e)
            rel = np.median(np.abs(p - e) / e) * 100
            print(f"  {key:8s} Pearson r {r_:.3f}, Spearman {rho:.3f}; PPG minus ECG: bias {bias:+.2f} {unit}, sd {sd:.2f}; "
                  f"median |error| {rel:.1f} % of ECG value; ECG median {np.median(e):.1f}, range {e.min():.1f} to {e.max():.1f}")
            ax[row, j].scatter(e, p, s=12, alpha=.6)
            lim = [0, max(e.max(), p.max()) * 1.05]
            ax[row, j].plot(lim, lim, "k--", lw=1)
            ax[row, j].set(title=f"{name}\n{key}: r = {r_:.2f}", xlabel=f"ECG ({unit})", ylabel=f"PPG ({unit})")
    fig.tight_layout()
    fig.savefig("figures/day6_prv.png", dpi=110)

    # second figure: one recording, beat by beat
    k = max(res, key=lambda q: len(res[q]["iv"]["rr"]))
    a = res[k]
    sl = slice(0, 120)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(a["iv"]["rr"][sl], "k.-", lw=.8, label="ECG RR")
    ax[0].plot(a["iv"]["pp"][sl], "r.-", lw=.8, label="PPG pulse interval")
    ax[0].set(title=f"recording {k}: first 120 intervals", xlabel="beat", ylabel="ms")
    ax[0].legend()
    ax[1].hist(iv_d[np.abs(iv_d) < 150], bins=60)
    ax[1].set(title="PPG interval minus ECG interval (ms), all beats", xlabel="ms", ylabel="count")
    fig.tight_layout()
    fig.savefig("figures/day6_beats.png", dpi=110)


if __name__ == "__main__":
    main()
