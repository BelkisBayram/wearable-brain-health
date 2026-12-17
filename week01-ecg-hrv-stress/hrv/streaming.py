"""Run the C streaming detector (embedded/stream_hrv.c) from Python, for testing."""
import ctypes as ct
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / "embedded" / "stream_hrv.c"
COMPILER = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")


class Result(ct.Structure):
    _fields_ = [("intervals", ct.c_uint32), ("rejected", ct.c_uint32),
                ("mean_hr", ct.c_float), ("sdnn", ct.c_float),
                ("rmssd", ct.c_float), ("pnn50", ct.c_float)]


@lru_cache(maxsize=None)
def library():
    """Compile the C file into a temporary shared library and load it once."""
    if COMPILER is None:
        raise RuntimeError("no C compiler found")
    target = Path(tempfile.mkdtemp()) / "stream_hrv.so"
    subprocess.run([COMPILER, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared",
                    "-fPIC", str(SOURCE), "-o", str(target), "-lm"], check=True)
    lib = ct.CDLL(str(target))
    lib.hrv_init.argtypes = [ct.c_void_p, ct.c_uint32]
    lib.hrv_push.argtypes = [ct.c_void_p, ct.c_float, ct.POINTER(ct.c_uint32)]
    lib.hrv_read.argtypes = [ct.c_void_p, ct.POINTER(Result)]
    lib.hrv_read.restype = None
    lib.hrv_state_size.restype = ct.c_size_t
    return lib


def run_stream(signal, fs):
    """Feed a recording one sample at a time.

    Returns (R-peak sample numbers, sample number at which each was reported, HRV dict).
    """
    lib = library()
    state = ct.create_string_buffer(lib.hrv_state_size())
    if lib.hrv_init(state, int(fs)) != 0:
        raise ValueError(f"unsupported sampling rate: {fs}")
    index = ct.c_uint32()
    peaks, reported = [], []
    for n, sample in enumerate(np.asarray(signal, dtype=float).tolist()):
        if lib.hrv_push(state, sample, ct.byref(index)):
            peaks.append(index.value)
            reported.append(n)
    result = Result()
    lib.hrv_read(state, ct.byref(result))
    values = {name: getattr(result, name) for name, _ in Result._fields_}
    return np.array(peaks, dtype=int), np.array(reported, dtype=int), values
