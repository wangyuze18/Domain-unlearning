"""按实验的样本加权口径汇总 F↓、R↑ 和 HM↑，可按遗忘域数量分组。"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from data.common import forget_domains
from method.evaluation import pooled_metrics


def read_scores(path, report, forget):
    # 新结果直接读全精度指标。旧结果用逐图预测复算，不能把域均值当作样本均值。
    pooled = report.get("metrics", {}).get("pooled")
    if pooled is None:
        predictions = path.with_name("predictions.npz")
        if not predictions.is_file():
            raise FileNotFoundError(f"Missing both metrics.pooled and {predictions}")
        with np.load(predictions, allow_pickle=False) as arrays:
            blocks = {
                d: {"preds": arrays[f"{d}_preds"], "labels": arrays[f"{d}_labels"]}
                for d in report["accuracy"]
            }
        pooled = pooled_metrics(blocks, forget)
    return pooled["F"], pooled["R"], pooled["HM"]


def dataset_rows(root):
    """兼容直接指定的输出目录和按数据集组织的上级目录。"""
    pattern = "*/*/n*_seed*/cf*/metrics.json"
    for path in sorted([*root.glob(pattern), *root.glob("*/" + pattern)]):
        report = json.loads(path.read_text(encoding="utf-8"))
        cfg = report["train"]
        if cfg.get("evaluation_set", "all") != "all":
            raise ValueError(f"Expected full-image evaluation in {path}")
        forget = forget_domains(cfg["forget"], tuple(report["accuracy"]))
        yield [
            cfg.get("dataset", "officehome"),
            report["method"],
            "+".join(forget),
            cfg["shots"],
            cfg["seed"],
            cfg.get("gamma", [1.0])[0],
            cfg["epochs"],
            *read_scores(path, report, forget),
        ]


def grouped_rows(root):
    groups = defaultdict(dict)
    for dataset, method, forget, shots, seed, gamma, epochs, *scores in dataset_rows(root):
        domains = tuple(sorted(forget.split("+")))
        key = dataset, method, len(domains), shots, seed, gamma, epochs
        if domains in groups[key]:
            raise ValueError(f"Duplicate result for {key}: {forget}")
        groups[key][domains] = scores

    # 每个域组合已经独立计算过 HM。三列分别等权平均，最后才对显示值取舍入。
    for key, tasks in groups.items():
        yield [*key, len(tasks), *(mean(values) for values in zip(*tasks.values()))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("outputs"))
    parser.add_argument(
        "--by-size", action="store_true", help="average over equal-size forget sets"
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    columns = [
        "dataset",
        "method",
        "size" if args.by_size else "forget",
        "shots",
        "seed",
        "gamma",
        "epochs",
    ]
    if args.by_size:
        columns.append("tasks")
    writer.writerow([*columns, "F", "R", "HM"])
    writer.writerows(grouped_rows(args.root) if args.by_size else dataset_rows(args.root))
