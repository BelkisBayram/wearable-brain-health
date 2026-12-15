"""Download and read a public ECG recording with beat annotations (MIT-BIH record 100)."""
import urllib.request
from pathlib import Path

import numpy as np

# Small copy of MIT-BIH Arrhythmia Database record 100, kept in the wfdb-python repository.
URL = "https://raw.githubusercontent.com/MIT-LCP/wfdb-python/master/sample-data/"
FILES = ("100.dat", "100.hea", "100.atr")
# Annotation symbols that mark a heartbeat (others, such as '+', mark rhythm changes).
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


def download(directory="data"):
    """Fetch the three record files once; later calls reuse the local copy."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = directory / name
        if not target.exists():
            with urllib.request.urlopen(URL + name, timeout=60) as response:
                target.write_bytes(response.read())
    return directory / "100"


def load_record(directory="data", channel="MLII"):
    """Return (signal in mV, sampling rate, reference beat times in s, beat symbols)."""
    import wfdb

    base = str(download(directory))
    record = wfdb.rdrecord(base)
    annotation = wfdb.rdann(base, "atr")
    signal = record.p_signal[:, record.sig_name.index(channel)]
    keep = np.array([s in BEAT_SYMBOLS for s in annotation.symbol])
    times = annotation.sample[keep] / record.fs
    symbols = np.array(annotation.symbol)[keep]
    return signal, record.fs, times, symbols
