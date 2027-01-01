"""Event-level matching: is each predicted crossing a real vehicle?"""


def match_events(pred_frames, ref_frames, tolerance_frames):
    """Greedy one-to-one matching of predicted and reference crossing times.

    Returns (true_positives, false_positives, false_negatives).
    """
    pred = sorted(pred_frames)
    ref = sorted(ref_frames)
    used = set()
    tp = 0
    for p in pred:
        best, best_d = None, None
        for i, r in enumerate(ref):
            if i in used:
                continue
            d = abs(p - r)
            if d <= tolerance_frames and (best_d is None or d < best_d):
                best, best_d = i, d
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred) - tp, len(ref) - tp


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
