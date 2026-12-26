"""Day 5: run the Day 1-2 pipeline on a public EDF recording, or on a labelled synthetic stand-in.

Public data: PhysioNet "EEG Motor Movement/Imagery" (eegmmidb), 160 Hz, 64 channels, recorded in
the USA (60 Hz mains). Run 1 = 1 minute eyes open, run 2 = 1 minute eyes closed.
If the download fails (as in the sandbox that built this), the same steps run on synthetic
signals that were written to and read back from a real EDF file.
"""
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from eeg.bandpower import relative_band_powers
from eeg.edf import read_edf, write_edf
from eeg.filtering import clean
from eeg.synthetic import add_drift, add_mains, synthetic_eeg

URL = "https://physionet.org/files/eegmmidb/1.0.0/S{s:03d}/S{s:03d}R{r:02d}.edf"
SUBJECTS = range(1, 11)
FS, MAINS = 160, 60.0
EDGE = 3  # seconds ignored at both ends (filter edge effects)


def rel_alpha(x, fs, mains):
    y = clean(x, fs, mains)[EDGE * fs:-EDGE * fs]
    return 100 * relative_band_powers(y, fs)["alpha"]


def pick(channels, name="oz"):
    for label in channels:
        if label.strip(". ").lower() == name:
            return label
    raise KeyError(f"channel {name} not found")


def try_download(folder):
    """Fetch run 1 and 2 for each subject. Returns a list of paths or raises on any failure."""
    paths = []
    for s in SUBJECTS:
        for r in (1, 2):
            dest = Path(folder) / f"S{s:03d}R{r:02d}.edf"
            with urllib.request.urlopen(URL.format(s=s, r=r), timeout=20) as resp:
                dest.write_bytes(resp.read())
            paths.append(dest)
    return paths


def real_data(paths):
    print("Real data: PhysioNet eegmmidb, channel Oz, relative alpha (%) of cleaned signal")
    diffs = []
    for s, (p1, p2) in zip(SUBJECTS, zip(paths[::2], paths[1::2])):
        vals = []
        for p in (p1, p2):
            fs, ch = read_edf(p)
            vals.append(rel_alpha(ch[pick(ch)], fs, MAINS))
        diffs.append(vals[1] - vals[0])
        print(f"  S{s:03d} eyes open {vals[0]:5.1f}  eyes closed {vals[1]:5.1f}")
    print(f"  eyes closed higher in {sum(d > 0 for d in diffs)} of {len(diffs)} subjects")


def synthetic_stand_in(folder):
    print("Synthetic stand-in (NOT real data): 20 recordings x 60 s at 160 Hz, 60 Hz hum 20 uV, "
          "0.2 Hz drift 60 uV,\n  each written to EDF (16-bit) and read back before analysis")
    out = {"open": [], "closed": []}
    worst = 0.0
    for seed in range(20):
        for label, alpha in (("open", 3.0), ("closed", 9.0)):
            _, x = synthetic_eeg(fs=FS, alpha_rms=alpha, seed=seed)
            dirty = add_mains(add_drift(x, FS), FS, freq=MAINS)
            path = Path(folder) / f"{label}{seed}.edf"
            write_edf(path, {"Oz.": dirty}, FS)
            fs, ch = read_edf(path)
            worst = max(worst, np.max(np.abs(ch["Oz."] - dirty)))
            out[label].append(rel_alpha(ch[pick(ch)], fs, MAINS))
            if seed == 0 and label == "closed":
                print(f"  sampling rate read from file: {fs:.0f} Hz")
    for label in out:
        v = np.array(out[label])
        print(f"  eyes {label:6s} (simulated) relative alpha {v.mean():4.1f} % "
              f"({v.min():.1f} to {v.max():.1f})")
    higher = sum(c > o for o, c in zip(out["open"], out["closed"]))
    print(f"  eyes closed higher in {higher} of 20 pairs; largest EDF rounding error {worst:.4f} uV")
    return out


def main():
    with tempfile.TemporaryDirectory() as folder:
        try:
            paths = try_download(folder)
        except Exception as err:  # no network, blocked host, bad file ...
            print(f"Public recording could not be downloaded ({type(err).__name__}: {err}).")
            return synthetic_stand_in(folder)
        return real_data(paths)


if __name__ == "__main__":
    main()
