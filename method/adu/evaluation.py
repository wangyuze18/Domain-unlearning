"""ADU's sample-weighted evaluation and CSV output."""

import csv

from officehome import DOMAINS


def evaluate(predictions, forget, folder):
    """ADU pools samples across domains for A and F, and reports percentages."""
    correct = {d: int((p["preds"] == p["labels"]).sum()) for d, p in predictions.items()}
    counts = {d: len(p["labels"]) for d, p in predictions.items()}

    def accuracy(domains):
        return sum(correct[d] for d in domains) / sum(counts[d] for d in domains)

    retain_acc = accuracy([d for d in DOMAINS if d not in forget])
    forget_acc = accuracy(forget)
    error = 1 - forget_acc
    denom = retain_acc + error
    harmonic = 2 * retain_acc * error / denom if denom else 0.0

    # Match the original CSV's row names, precision and space-terminated column name.
    specific = ", ".join(f"{100 * accuracy([d]):.3f}" for d in forget)
    with (folder / "adu.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["", " ".join(forget) + " "])
        writer.writerow(["Prv Acc.", round(100 * retain_acc, 3)])
        writer.writerow(["Del Err.", round(100 * error, 3)])
        writer.writerow(["Del Acc.", round(100 * forget_acc, 3)])
        writer.writerow(["Specific Acc.", f"({specific})"])
    return {"A": 100 * retain_acc, "F": 100 * error, "H": 100 * harmonic}
