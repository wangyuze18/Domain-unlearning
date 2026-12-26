"""Summarize complete training runs, including runs without saved weights."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def scores(accuracy, forget):
    f = accuracy[forget]
    r = mean(v for d, v in accuracy.items() if d != forget)
    e = 100 - f
    return f, r, 2 * e * r / (e + r) if e + r else 0.0


def rows(root):
    for path in sorted(root.glob("*/*/n*_seed*/cf*/metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        cfg = report["train"]
        yield [
            report["method"],
            cfg["forget"],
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
