"""Run the C detector (embedded/eeg_stream.c) from Python, for testing, plus a slow reference.

The C code is compiled with strict warnings into a temporary shared library. A Python loop feeds it
one sample at a time, exactly as a microcontroller's interrupt would.
"""
import ctypes as ct
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

EMBEDDED = Path(__file__).resolve().parent.parent / "embedded"
SOURCE = EMBEDDED / "eeg_stream.c"
COMPILER = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
NFEAT, NBANDS, WINDOW_S, WARMUP_S, CAL_S = 3, 4, 8, 10, 120
STATUS = {0: "rejected", 1: "calibrating", 2: "scored"}


class Model(ct.Structure):
    _fields_ = [("mean", ct.c_float * NFEAT), ("scale", ct.c_float * NFEAT),
                ("w", ct.c_float * NFEAT), ("b", ct.c_float)]


class Result(ct.Structure):
    _fields_ = [("end_second", ct.c_uint32), ("status", ct.c_int),
                ("power", ct.c_float * NBANDS), ("feat", ct.c_float * NFEAT),
                ("prob_drowsy", ct.c_float), ("drowsy", ct.c_int)]


def make_model(mean=(0, 0, 0), scale=(1, 1, 1), w=(0, 0, 0), b=0.0):
    m = Model()
    m.mean[:], m.scale[:], m.w[:], m.b = list(mean), list(scale), list(w), b
    return m


@lru_cache(maxsize=None)
def library():
    """Compile the C file into a temporary shared library and load it once."""
    if COMPILER is None:
        raise RuntimeError("no C compiler found")
    target = Path(tempfile.mkdtemp()) / "eeg_stream.so"
    subprocess.run([COMPILER, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    str(SOURCE), "-o", str(target), "-lm"], check=True)
    lib = ct.CDLL(str(target))
    lib.eeg_init.argtypes = [ct.c_void_p, ct.c_uint32, ct.POINTER(Model)]
    lib.eeg_push.argtypes = [ct.c_void_p, ct.c_float, ct.POINTER(Result)]
    lib.eeg_state_size.restype = ct.c_size_t
    return lib


def run_stream(x, fs, model=None):
    """Feed a recording one sample at a time. Returns a list of dicts, one per second from the
    10th: end_second, status (text), power (4), feat (3), prob_drowsy, drowsy."""
    lib = library()
    model = model if model is not None else make_model()
    state = ct.create_string_buffer(lib.eeg_state_size())
    if lib.eeg_init(state, int(fs), ct.byref(model)) != 0:
        raise ValueError(f"unsupported sampling rate: {fs}")
    res, out = [], Result()
    for sample in np.asarray(x, dtype=float).tolist():
        if lib.eeg_push(state, sample, ct.byref(out)):
            res.append({"end_second": out.end_second, "status": STATUS[out.status],
                        "power": np.array(out.power[:]), "feat": np.array(out.feat[:]),
                        "prob_drowsy": out.prob_drowsy, "drowsy": out.drowsy})
    return res


def state_size():
    return int(library().eeg_state_size())


def reference_band_powers(x, fs):
    """The same filter chain with scipy (double precision): mean-square band power of each 8 s
    window, one row per second from the 10th. The check that the C code does what it should."""
    def sos(fc, kind):
        return butter(2, fc, btype=kind, fs=fs, output="sos")
    u = sosfilt(sos(0.5, "high"), np.asarray(x, dtype=float))
    chains = [[sos(4, "low")], [sos(4, "high"), sos(8, "low")],
              [sos(8, "high"), sos(13, "low")], [sos(13, "high"), sos(30, "low")]]
    per_second = []
    for chain in chains:
        v = u
        for s in chain:
            v = sosfilt(s, v)
        n = len(v) // int(fs)
        per_second.append((v[:n * int(fs)] ** 2).reshape(n, int(fs)).mean(axis=1))
    per_second = np.array(per_second).T  # seconds x bands
    ends = np.arange(max(WARMUP_S, WINDOW_S), len(per_second) + 1)
    return ends, np.array([per_second[e - WINDOW_S:e].mean(axis=0) for e in ends])


def features_from_power(p):
    """log(theta/alpha), log((theta+alpha)/beta), log(share of beta) from band powers (n x 4)."""
    p = np.asarray(p, dtype=float)
    return np.column_stack([np.log(p[:, 1] / p[:, 2]), np.log((p[:, 1] + p[:, 2]) / p[:, 3]),
                            np.log(p[:, 3] / p.sum(axis=1))])
