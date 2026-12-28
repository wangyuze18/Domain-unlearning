"""Summarize complete training runs, including runs without saved weights."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from data.common import forget_domains


def scores(accuracy, forget):
    domains = forget_domains(forget, tuple(accuracy))
    f = mean(accuracy[d] for d in domains)
    r = mean(v for d, v in accuracy.items() if d not in domains)
    e = 100 - f
    return f, r, 2 * e * r / (e + r) if e + r else 0.0


def rows(root):
    for path in sorted(root.glob("*/*/n*_seed*/cf*/metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        cfg = report["train"]
        yield [
            report["method"],
            "+".join(forget_domains(cfg["forget"], tuple(report["accuracy"]))),
            cfg["shots"],
            cfg["seed"],
            cfg.get("gamma", [1])[0],
            cfg["epochs"],
            *scores(report["accuracy"], cfg["forget"]),
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("outputs"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["method", "forget", "shots", "seed", "gamma", "epochs", "F", "R", "HM"])
    writer.writerows(rows(p.parse_args().root))
