"""Domain-balanced OVDU and LUR metrics. Accuracies are fractions, not percentages."""

import numpy as np


def _accuracy(predictions, domains, classes):
    values = []
    for domain in domains:
        if domain not in predictions:
            continue
        block = predictions[domain]
        correct = block["preds"] == block["labels"]
        if classes is not None:
            correct = correct[np.isin(block["labels"], classes)]
        if correct.size:
            values.append(correct.mean())
    return float(np.mean(values)) if values else None


def _difference(a, b):
    return None if a is None or b is None else a - b


def _harmonic(forget, retain):
    if forget is None or retain is None:
        return None
    error = 1.0 - forget
    return 2.0 * error * retain / (error + retain) if error + retain else 0.0


def config_metrics(predictions, baseline, forget, retain, seen, heldout):
    """Compare the updated model with zero-shot CLIP on each class partition."""
    partitions = {"seen": list(seen) or None, "unseen": list(heldout), "all": None}

    def primary(outputs):
        return {
            f"A_{side}_{part}": _accuracy(outputs, domains, classes)
            for side, domains in (("f", forget), ("r", retain))
            for part, classes in partitions.items()
        }

    current, initial = primary(predictions), primary(baseline)
    derived = {
        f"H_{part}": _harmonic(current[f"A_f_{part}"], current[f"A_r_{part}"])
        for part in partitions
    }
    for part in ("seen", "unseen"):
        f, r = f"A_f_{part}", f"A_r_{part}"
        # Keep the legacy harmonic score against the entire retain set.
        derived[f"H_{part}_old"] = _harmonic(current[f], current["A_r_all"])
        derived[f"S_{part}"] = _difference(
            _difference(initial[f], current[f]), _difference(initial[r], current[r])
        )
    for side in ("f", "r"):
        derived[f"gap_{side}"] = _difference(current[f"A_{side}_seen"], current[f"A_{side}_unseen"])
    s, u = derived["S_seen"], derived["S_unseen"]
    derived["S_ratio"] = u / s if s is not None and abs(s) >= 0.02 and u is not None else None
    return {
        "primary_quantities": current,
        "zeroshot_primary_quantities": initial,
        "derived_quantities": derived,
    }
