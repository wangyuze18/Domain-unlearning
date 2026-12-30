"""Full-data domain combinations, fixed manifests and dataset-aware configuration."""

import io
import json
import unittest
from contextlib import redirect_stderr
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from data.mini_domainnet import MiniDomainNet
from data.pacs import PACS
from main import DATASETS, FRACTIONS, load_checkpoint, output_folders, parse
from method.ovdu.fisher import fisher_threshold
from summarize import grouped_rows


class DatasetTests(unittest.TestCase):
    def test_full_protocol_and_all_combinations(self):
        paths = set()
        for ds, adapter in DATASETS.items():
            for method in ("adu", "ovdu", "lur"):
                base = ["--method", method, "--dataset", ds]
                self.assertEqual(parse(base)[1].forget, [adapter.domains[0]])
                for size in (1, 2, 3):
                    for domains in combinations(adapter.domains, size):
                        args, cfg, _ = parse(base + ["--forget", *reversed(domains)])
                        self.assertEqual(cfg.forget, list(domains))
                        self.assertEqual((cfg.shots, cfg.gamma, cfg.seed), (8, list(FRACTIONS), 42))
                        self.assertFalse(cfg.save_model)
                        paths.update(output_folders(args, cfg).values())
                for invalid in (list(adapter.domains), ["invalid"], [adapter.domains[0]] * 2):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        parse(base + ["--forget", *invalid])
        self.assertEqual(len(paths), 504)

    def test_dataset_aware_fisher_threshold(self):
        for model in ("ViT-B-16-quickgelu", "ViT-L-14-quickgelu"):
            large = model == "ViT-L-14-quickgelu"
            for ds, adapter in DATASETS.items():
                _, cfg, _ = parse(["--method", "ovdu", "--dataset", ds])
                cfg.model = model
                cfg.gamma = list(FRACTIONS)
                for domain in adapter.domains:
                    cfg.forget = [domain]
                    if ds == "mini_domainnet":
                        real, other = (0.15, 0.3) if large else (0.3, 0.5)
                        later = real if domain == "real" else other
                        expected = [0.3, later, later, later]
                    else:
                        expected = [0.15 if domain in ("photo", "real_world") else 0.3] * 4
                    with self.subTest(model=model, dataset=ds, domain=domain):
                        self.assertEqual([fisher_threshold(cfg, g) for g in FRACTIONS], expected)
                for k in (2, 3):
                    for domains in combinations(adapter.domains, k):
                        cfg.forget = list(domains)
                        self.assertTrue(all(fisher_threshold(cfg, g) == 0.3 for g in FRACTIONS))
                cfg.fisher_threshold = 0.7
                self.assertEqual(fisher_threshold(cfg), 0.7)

    def test_large_model_and_fisher_override_from_yaml(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ovdu.yaml"
            path.write_text("model: ViT-L-14-quickgelu\ndataset: mini_domainnet\nforget: real\n")
            _, cfg, _ = parse(["--method", "ovdu", "--config", str(path), "--gamma", "0.5"])
            self.assertEqual(fisher_threshold(cfg), 0.15)
            cfg.gamma = [0.25, 0.5]
            with self.assertRaisesRegex(ValueError, "current gamma"):
                fisher_threshold(cfg)
            cfg.fisher_threshold = 0.7
            self.assertEqual(fisher_threshold(cfg, 0.25), 0.7)
            self.assertEqual(fisher_threshold(cfg, 0.5), 0.7)
            path.write_text("model: unknown\n")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(["--method", "ovdu", "--config", str(path)])

    def test_pacs_reads_every_source_row_even_with_old_split(self):
        rows = [(d, y) for d in PACS.domains for y in range(7) for _ in range(10)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps({"seed": 42, "rows": rows, "test": list(range(0, 280, 5))}))
            data = PACS(tmp)
            for d in data.domains:
                self.assertEqual(len(data.train[d]), 70)
                self.assertEqual(
                    [label for _, label in data.train[d]], [i // 10 for i in range(70)]
                )
            path.write_text(json.dumps({"rows": rows}))
            self.assertEqual(PACS(tmp).train, data.train)
            path.write_text(json.dumps({"rows": [["invalid", 0]]}))
            with self.assertRaises(ValueError):
                PACS(tmp)

    def test_fixed_domainnet_manifests(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "splits_mini"
            folder.mkdir()
            for d in MiniDomainNet.domains:
                for split in ("train", "test"):
                    (folder / f"{d}_{split}.txt").write_text(
                        "".join(f"{d}/class_{i}/{split}.jpg {i}\n" for i in reversed(range(126)))
                    )
            data = MiniDomainNet(tmp)
            self.assertEqual(data.classnames[90], "class 90")
            self.assertEqual(data.train["real"][0][1], 125)
            self.assertEqual(len(data.train["real"]), 252)
            self.assertTrue(data.train["real"][0][0].endswith("train.jpg"))
            self.assertTrue(data.train["real"][126][0].endswith("test.jpg"))
            (folder / "real_test.txt").write_text("real/class_0/train.jpg 0\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                MiniDomainNet(tmp)

    def test_dataset_from_yaml_and_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("dataset: pacs\nforget: [sketch, photo]\n")
            _, cfg, _ = parse(["--method", "ovdu", "--config", str(path)])
            args, _, _ = parse(["--model", str(path), "--evaluation"])
            saved = {"method": "ovdu", "train": vars(cfg), "state_dict": {}}
            with patch("torch.load", return_value=saved):
                restored, _, _ = load_checkpoint(args)
            self.assertEqual(restored.dataset, "pacs")
            self.assertEqual(restored.forget, ["photo", "sketch"])

    def test_groups_average_task_hm_without_mixing_datasets_and_seeds(self):
        with TemporaryDirectory() as tmp:
            for ds, seed in (("pacs", 42), ("pacs", 7), ("officehome", 42)):
                domains = DATASETS[ds].domains
                # 两个组合的 HM 均为 0。先平均 F、R 再计算 HM 会错误地得到 50。
                for domain, value in zip(domains, [0, 100]):
                    folder = Path(tmp) / ds / "ovdu" / domain / f"n8_seed{seed}" / "cf1"
                    folder.mkdir(parents=True)
                    cfg = {
                        "dataset": ds,
                        "shots": 8,
                        "seed": seed,
                        "epochs": 10,
                        "forget": [domain],
                        "gamma": [1],
                    }
                    pooled = {"F": value, "R": value, "HM": 0}
                    report = {
                        "method": "ovdu",
                        "train": cfg,
                        "accuracy": dict.fromkeys(domains, value),
                        "metrics": {"pooled": pooled},
                    }
                    (folder / "metrics.json").write_text(json.dumps(report))
            grouped = list(grouped_rows(Path(tmp)))
            self.assertEqual(len(grouped), 3)
            self.assertTrue(all(row[2] == 1 and row[7:] == [2, 50, 50, 0] for row in grouped))

    def test_archive_without_pooled_metrics_uses_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "adu" / "art+clipart" / "n8_seed42" / "cf1"
            p.mkdir(parents=True)
            cfg = {"shots": 8, "seed": 42, "epochs": 50, "forget": ["art", "clipart"], "gamma": [1]}
            acc = {"art": 100, "clipart": 0, "product": 100, "real_world": 0}
            report = {"method": "adu", "train": cfg, "accuracy": acc, "metrics": {"F": 75, "A": 40}}
            path = p / "metrics.json"
            path.write_text(json.dumps(report))
            with self.assertRaises(FileNotFoundError):
                list(grouped_rows(Path(tmp)))
            arrays = {}
            for d, n in zip(acc, [1, 3, 2, 3]):
                arrays[d + "_labels"] = np.zeros(n, dtype=int)
                arrays[d + "_preds"] = np.full(n, int(acc[d] == 0))
            np.savez(p / "predictions.npz", **arrays)
            f, r, h = next(grouped_rows(Path(tmp)))[-3:]
            self.assertEqual((f, r), (25, 40))
            self.assertAlmostEqual(h, 2 * 75 * 40 / 115)
            cfg["evaluation_set"] = "holdout"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "full-image"):
                list(grouped_rows(Path(tmp)))
