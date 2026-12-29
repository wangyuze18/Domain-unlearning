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
from summarize import grouped_rows, scores


class DatasetTests(unittest.TestCase):
    def test_full_protocol_and_all_combinations(self):
        paths = set()
        for ds, adapter in DATASETS.items():
            for method in ("adu", "ovdu"):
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
        self.assertEqual(len(paths), 336)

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
            path.write_text(json.dumps(dict(seed=42, rows=rows, test=list(range(0, 280, 5)))))
            data = PACS(tmp)
            self.assertIsNone(data.split_seed)
            self.assertFalse(data.val)
            legacy = PACS(tmp, legacy_holdout=True)
            for d in data.domains:
                self.assertEqual(len(data.train[d]), 70)
                self.assertCountEqual(data.train[d], legacy.train[d] + legacy.val[d])
            path.write_text(json.dumps({"rows": rows}))
            self.assertEqual(PACS(tmp).train, data.train)
            with self.assertRaisesRegex(ValueError, "original split"):
                PACS(tmp, legacy_holdout=True)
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
            self.assertIsNone(data.split_seed)
            self.assertEqual(data.classnames[90], "class 90")
            self.assertEqual(data.train["real"][0][1], 125)
            self.assertEqual(len(data.train["real"]), 252)
            self.assertFalse(data.val)
            legacy = MiniDomainNet(tmp, legacy_holdout=True)
            self.assertEqual(data.train["real"], legacy.train["real"] + legacy.val["real"])
            (folder / "real_test.txt").write_text("real/class_0/train.jpg 0\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                MiniDomainNet(tmp)

    def test_dataset_from_yaml_and_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("dataset: pacs\nforget: [sketch, photo]\n")
            _, cfg, _ = parse(["--method", "ovdu", "--config", str(path)])
            args, _, _ = parse(["--model", str(path), "--evaluation"])
            saved = dict(method="ovdu", train=vars(cfg), state_dict={})
            with patch("torch.load", return_value=saved):
                restored, _, _ = load_checkpoint(args)
            self.assertEqual(restored.dataset, "pacs")
            self.assertEqual(restored.forget, ["photo", "sketch"])

    def test_grouping_does_not_mix_datasets_or_seeds(self):
        with TemporaryDirectory() as tmp:
            expected = []
            for ds, seed in (("pacs", 42), ("pacs", 7), ("officehome", 42)):
                domains = DATASETS[ds].domains
                acc = dict(zip(domains, [50, 40, 95, 10]))
                for domain in domains[:2]:
                    cfg = dict(dataset=ds, shots="all", seed=seed, epochs=10, forget=[domain])
                    folder = Path(tmp) / ds / "ovdu" / domain / f"nall_seed{seed}" / "cf1"
                    folder.mkdir(parents=True)
                    (folder / "metrics.json").write_text(
                        json.dumps(dict(method="ovdu", train=cfg, accuracy=acc))
                    )
                    if ds == "pacs" and seed == 42:
                        expected.append(scores(acc, [domain]))
            grouped = list(grouped_rows(Path(tmp)))
            self.assertEqual(len(grouped), 3)
            self.assertTrue(all(row[2] == 1 and row[7] == 2 for row in grouped))
            f, r, old_h = (sum(values) / 2 for values in zip(*expected))
            self.assertAlmostEqual(grouped[0][-1], 2 * (100 - f) * r / (100 - f + r))
            self.assertNotAlmostEqual(grouped[0][-1], old_h)
            legacy = list(grouped_rows(Path(tmp), "mean-task"))
            self.assertAlmostEqual(legacy[0][-1], old_h)

    def test_summary_rejects_mixed_training_and_held_out_results(self):
        with TemporaryDirectory() as tmp:
            for d in ("art", "clipart"):
                folder = Path(tmp) / "ovdu" / d / "nall_seed42" / "cf1"
                folder.mkdir(parents=True)
                cfg = dict(shots="all", seed=42, epochs=10, forget=[d])
                if d == "art":
                    cfg["evaluation_set"] = "train"
                acc = dict.fromkeys(DATASETS["officehome"].domains, 50)
                (folder / "metrics.json").write_text(
                    json.dumps(dict(method="ovdu", train=cfg, accuracy=acc))
                )
            with self.assertRaisesRegex(ValueError, "separate roots"):
                list(grouped_rows(Path(tmp)))

    def test_ovdu_table_one_aggregation_and_zero_case(self):
        with TemporaryDirectory() as tmp:
            # A split where averaging the two HMs gives 0 but HM of the means gives 50.
            for d, value in (("art", 0), ("clipart", 100)):
                folder = Path(tmp) / "ovdu" / d / "nall_seed42" / "cf1"
                folder.mkdir(parents=True)
                cfg = dict(shots="all", seed=42, epochs=10, forget=[d])
                acc = dict.fromkeys(DATASETS["officehome"].domains, value)
                (folder / "metrics.json").write_text(
                    json.dumps(dict(method="ovdu", train=cfg, accuracy=acc))
                )
            self.assertEqual(next(grouped_rows(Path(tmp)))[-3:], [50, 50, 50])
            self.assertEqual(next(grouped_rows(Path(tmp), "mean-task"))[-1], 0)
            self.assertEqual(scores(dict(art=100, product=0), ["art"]), (100, 0, 0))

    def test_adu_protocol_pools_samples_and_uses_forget_error(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "adu" / "art+clipart" / "nall_seed42" / "cf1"
            p.mkdir(parents=True)
            cfg = dict(shots="all", seed=42, epochs=50, forget=["art", "clipart"])
            acc = dict(art=100, clipart=0, product=100, real_world=0)
            (p / "metrics.json").write_text(json.dumps(dict(method="adu", train=cfg, accuracy=acc)))
            arrays = {}
            for d, n in zip(acc, [1, 3, 2, 3]):
                arrays[d + "_labels"] = np.zeros(n, dtype=int)
                arrays[d + "_preds"] = np.full(n, int(acc[d] == 0))
            np.savez(p / "predictions.npz", **arrays)
            self.assertEqual(next(grouped_rows(Path(tmp)))[-3:], [50, 50, 50])
            err, mem, h = next(grouped_rows(Path(tmp), "adu"))[-3:]
            self.assertEqual((err, mem), (75, 40))
            self.assertAlmostEqual(h, 2 * 75 * 40 / 115)
