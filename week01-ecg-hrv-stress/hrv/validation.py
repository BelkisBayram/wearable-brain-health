"""Compare detected beats with reference (annotated) beats."""
import numpy as np


def match_beats(reference, detected, tolerance=0.15):
    """Pair each reference beat with at most one detected beat within tolerance (s).

    Both inputs are sorted beat times in seconds. Returns (pairs, missed, extra):
    pairs is an array of (reference_time, detected_time); missed are reference beats
    with no partner (false negatives); extra are detected beats with no partner
    (false positives). Every beat is used at most once.
    """
    reference = np.asarray(reference, dtype=float)
    detected = np.asarray(detected, dtype=float)
    pairs, used = [], np.zeros(detected.size, dtype=bool)
    for ref in reference:
        i = np.searchsorted(detected, ref)
        near = [j for j in (i - 1, i) if 0 <= j < detected.size and not used[j]
                and abs(detected[j] - ref) <= tolerance]
        if near:
            j = min(near, key=lambda k: abs(detected[k] - ref))
            used[j] = True
            pairs.append((ref, detected[j]))
    pairs = np.array(pairs).reshape(-1, 2)
    matched_ref = np.isin(reference, pairs[:, 0])
    return pairs, reference[~matched_ref], detected[~used]


def beat_scores(reference, detected, tolerance=0.15):
    """Sensitivity (share of true beats found) and precision (share of detections that are true)."""
    pairs, missed, extra = match_beats(reference, detected, tolerance)
    tp = len(pairs)
    return {"true_beats": len(reference), "detected": len(detected), "tp": tp,
            "missed": len(missed), "extra": len(extra),
            "sensitivity": tp / len(reference) if len(reference) else float("nan"),
            "precision": tp / len(detected) if len(detected) else float("nan")}
