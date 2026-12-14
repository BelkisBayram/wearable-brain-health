"""Detect and repair missed, false and ectopic beats before computing HRV."""
import numpy as np

TOLERANCE = 0.2  # an RR more than 20% away from the local median is suspicious


def local_median(rr, half_window=5):
    """Median of up to 2 * half_window + 1 intervals around each interval."""
    rr = np.asarray(rr, dtype=float)
    return np.array([np.median(rr[max(0, i - half_window):i + half_window + 1])
                     for i in range(rr.size)])


def correct_beats(r_times, tolerance=TOLERANCE):
    """Return (corrected beat times in s, list of (time, kind) repairs).

    kind is "extra" (beat removed), "ectopic" (beat moved), "missed" (beats
    inserted) or "unresolved" (suspicious, but left unchanged).
    """
    beats = [float(b) for b in r_times]
    if len(beats) < 3:
        return np.array(beats), []
    # The typical interval comes from the raw series; the median ignores outliers.
    times, typical = np.array(beats[1:]), local_median(np.diff(beats))
    repairs = []
    i = 0  # interval i runs from beats[i] to beats[i + 1]
    while i < len(beats) - 1:
        m = float(np.interp(beats[i + 1], times, typical))
        rr = beats[i + 1] - beats[i]
        if abs(rr - m) <= tolerance * m:
            i += 1
            continue
        following = beats[i + 2] - beats[i + 1] if i + 2 < len(beats) else None
        previous = beats[i] - beats[i - 1] if i > 0 else None
        if rr < m:
            # False detection: two pieces add up to one normal interval.
            merges = [(abs(rr + other - m), index)
                      for other, index in ((previous, i), (following, i + 1))
                      if other is not None and abs(rr + other - m) <= tolerance * m]
            if merges:
                index = min(merges)[1]
                repairs.append((beats.pop(index), "extra"))
                i = max(0, index - 1)
                continue
            # Ectopic beat: early, then a pause, together about two intervals.
            if (following is not None and following > m
                    and abs(rr + following - 2 * m) <= 2 * tolerance * m):
                repairs.append((beats[i + 1], "ectopic"))
                beats[i + 1] = (beats[i] + beats[i + 2]) / 2
                i += 2
                continue
        else:
            # Missed detection: the gap holds two or more normal intervals.
            n = int(round(rr / m))
            if n >= 2 and abs(rr / n - m) <= tolerance * m:
                new = list(np.linspace(beats[i], beats[i + 1], n + 1)[1:-1])
                beats[i + 1:i + 1] = new
                repairs.extend((float(b), "missed") for b in new)
                i += n
                continue
        repairs.append((beats[i + 1], "unresolved"))
        i += 1
    return np.array(beats), repairs
