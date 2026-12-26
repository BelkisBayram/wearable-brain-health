"""Minimal reader and writer for EDF files, the format most public EEG recordings use.

EDF = a 256-byte text header, then one 256-byte block per channel, then the data stored as
16-bit integers in records of (usually) one second. Each integer is turned back into microvolts
with a straight line defined by the channel's physical and digital minimum and maximum.
"""
import numpy as np


def _field(raw, start, size):
    return raw[start:start + size].decode("ascii", "replace").strip()


def read_edf(path):
    """Read an EDF file. Returns (fs, {channel name: signal in physical units, usually uV}).

    Channels with different sampling rates are not supported (a ValueError is raised), and
    annotation channels ("EDF Annotations") are skipped.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 256 or _field(raw, 0, 8) != "0":
        raise ValueError("not an EDF file")
    n_records = int(_field(raw, 236, 8))
    record_s = float(_field(raw, 244, 8))
    ns = int(_field(raw, 252, 4))
    if n_records < 0:
        raise ValueError("unknown number of records is not supported")
    base = 256

    def column(offset, width):
        return [_field(raw, base + offset * ns + i * width, width) for i in range(ns)]

    labels = column(0, 16)
    pmin, pmax = (np.array(column(104, 8), float), np.array(column(112, 8), float))
    dmin, dmax = (np.array(column(120, 8), float), np.array(column(128, 8), float))
    per_record = np.array(column(216, 8), int)
    keep = [i for i, name in enumerate(labels) if "annotations" not in name.lower()]
    if len({per_record[i] for i in keep}) > 1:
        raise ValueError("channels with different sampling rates are not supported")
    start = 256 * (ns + 1)
    data = np.frombuffer(raw, dtype="<i2", offset=start,
                         count=int(per_record.sum()) * n_records)
    data = data.reshape(n_records, int(per_record.sum()))
    edges = np.concatenate([[0], np.cumsum(per_record)])
    out = {}
    for i in keep:
        digital = data[:, edges[i]:edges[i + 1]].reshape(-1).astype(float)
        scale = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[labels[i]] = pmin[i] + (digital - dmin[i]) * scale
    rate = per_record[keep[0]] / record_s
    return (int(rate) if rate == int(rate) else float(rate)), out


def write_edf(path, signals, fs, physical_range=500.0):
    """Write channels (dict name -> uV array) to an EDF file with 1 s records.

    Values are rounded to 16-bit integers spanning +/- physical_range uV, so the step is about
    0.015 uV. Values beyond the range raise an error instead of being clipped silently.
    """
    fs = int(fs)
    names = list(signals)
    n = min(len(signals[k]) for k in names)
    n_records = n // fs
    ns = len(names)
    if np.max([np.max(np.abs(signals[k][:n_records * fs])) for k in names]) > physical_range:
        raise ValueError("signal exceeds the physical range")

    def pad(value, width):
        return str(value).ljust(width)[:width].encode("ascii")

    head = (pad("0", 8) + pad("", 80) + pad("", 80) + pad("01.01.00", 8) + pad("00.00.00", 8)
            + pad(256 * (ns + 1), 8) + pad("", 44) + pad(n_records, 8) + pad(1, 8) + pad(ns, 4))
    columns = [[name for name in names], [""] * ns, ["uV"] * ns, [-physical_range] * ns,
               [physical_range] * ns, [-32768] * ns, [32767] * ns, [""] * ns, [fs] * ns,
               [""] * ns]
    widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
    for col, width in zip(columns, widths):
        head += b"".join(pad(v, width) for v in col)
    scale = 65535.0 / (2 * physical_range)
    digital = np.stack([np.round((np.asarray(signals[k][:n_records * fs]) + physical_range) * scale
                                 - 32768).astype("<i2").reshape(n_records, fs)
                        for k in names], axis=1)  # records x channels x samples
    with open(path, "wb") as f:
        f.write(head)
        f.write(digital.astype("<i2").tobytes())
