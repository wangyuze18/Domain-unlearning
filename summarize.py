"""Summarize complete training runs, including runs without saved weights."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from data.common import forget_domains


def harmonic(erasure, retain):
    """Harmonic mean of forget error and retain accuracy, both in percent."""
    return 2 * erasure * retain / (erasure + retain) if erasure + retain else 0.0


def scores(accuracy, forget):
    domains = forget_domains(forget, tuple(accuracy))
    f = mean(accuracy[d] for d in domains)
    r = mean(v for d, v in accuracy.items() if d not in domains)
    return f, r, harmonic(100 - f, r)


def adu_scores(path, report):
    """Compute ADU's For, Mem and H by pooling samples within each side."""
    import numpy as np

    predictions = path.with_name("predictions.npz")
    if not predictions.exists():
        metrics = report.get("metrics", {})
        if report["method"] == "adu" and {"F", "A", "H"} <= metrics.keys():
            return metrics["F"], metrics["A"], metrics["H"]
        raise FileNotFoundError(f"ADU sample weighting requires {predictions}")
    domains = tuple(report["accuracy"])
    forget = forget_domains(report["train"]["forget"], domains)
    retain = [d for d in domains if d not in forget]
    with np.load(predictions, allow_pickle=False) as data:
        def pooled(selected):
            correct = total = 0
            for domain in selected:
                preds, labels = data[f"{domain}_preds"], data[f"{domain}_labels"]
                if preds.shape != labels.shape or labels.ndim != 1 or not labels.size:
                    raise ValueError(f"Inconsistent predictions for {domain} in {predictions}")
                correct += int(np.count_nonzero(preds == labels))
                total += labels.size
            return 100 * correct / total

        error, mem = 100 - pooled(forget), pooled(retain)
    return error, mem, harmonic(error, mem)


def dataset_rows(root, protocol="ovdu"):
    """Accept a single run root or a parent with one subdirectory per dataset."""
    pattern = "*/*/n*_seed*/cf*/metrics.json"
    evaluation_sets = set()
    for path in sorted([*root.glob(pattern), *root.glob("*/" + pattern)]):
        report = json.loads(path.read_text(encoding="utf-8"))
        cfg = report["train"]
        evaluation_sets.add(cfg.get("evaluation_set", "holdout"))
        if len(evaluation_sets) > 1:
            raise ValueError("Summarize different evaluation sets in separate roots")
        metrics = (
            adu_scores(path, report) if protocol == "adu"
            else scores(report["accuracy"], cfg["forget"])
        )
        yield cfg.get("dataset", "officehome"), [
            report["method"],
            "+".join(forget_domains(cfg["forget"], tuple(report["accuracy"]))),
            cfg["shots"],
            cfg["seed"],
            cfg.get("gamma", [1])[0],
            cfg["epochs"],
            *metrics,
        ]


def rows(root):
    """Keep the original per-run Python interface."""
    for _, row in dataset_rows(root):
        yield row


def grouped_rows(root, protocol="ovdu"):
    """OVDU A.2 aggregates accuracies before HM. ADU averages per-task H."""
    if protocol not in ("ovdu", "adu", "mean-task"):
        raise ValueError(f"Unknown aggregation protocol: {protocol}")
    groups = defaultdict(dict)
    for dataset, row in dataset_rows(root, protocol):
        method, forget, shots, seed, gamma, epochs, *metrics = row
        domains = tuple(sorted(forget.split("+")))
        key = dataset, method, len(domains), shots, seed, gamma, epochs
        if domains in groups[key]:
            raise ValueError(f"Duplicate result for {key}: {forget}")
        groups[key][domains] = metrics
    for key, tasks in groups.items():
        f, r, mean_h = (mean(values) for values in zip(*tasks.values()))
        h = harmonic(100 - f, r) if protocol == "ovdu" else mean_h
        yield [*key, len(tasks), f, r, h]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("outputs"))
    p.add_argument("--by-size", action="store_true", help="average over forget sets of equal size")
    p.add_argument(
        "--protocol", choices=("ovdu", "adu", "mean-task"), default="ovdu",
        help="OVDU Appendix A.2 (default), sample-weighted ADU, or legacy mean of domain-balanced HMs",
    )
    args = p.parse_args()
    names = ["For", "Mem", "H"] if args.protocol == "adu" else ["F", "R", "HM"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.by_size:
        writer.writerow(["dataset", "method", "size", "shots", "seed", "gamma", "epochs",
                         "tasks", *names])
        writer.writerows(grouped_rows(args.root, args.protocol))
    else:
        writer.writerow(["dataset", "method", "forget", "shots", "seed", "gamma", "epochs",
                         *names])
        writer.writerows([dataset, *row] for dataset, row in dataset_rows(args.root, args.protocol))
