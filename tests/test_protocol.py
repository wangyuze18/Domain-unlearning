"""Fast configuration, split and output checks. No GPU or upstream checkout needed."""

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from officehome import DOMAINS, parse_name, split_rows
from summarize import rows, scores
from train import output_folders, parse, save_run


class ProtocolTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(parse_name("folder/Real World/Alarm_Clock/xxx.jpg"), (3, "Alarm_Clock"))
        data = [
            {"d": d, "y": c, "hash": f"{d}/{c}/{i}"}
            for d in range(4)
            for c in range(65)
            for i in range(6)
        ]
        data.append({"d": 2, "y": 18, "hash": "0/0/1"})
        split_rows(data, 2026, 0.2)
        train, test = ([r for r in data if r["test"] == flag] for flag in (False, True))
        self.assertTrue({r["hash"] for r in train}.isdisjoint(r["hash"] for r in test))
        for part in (train, test):
            self.assertEqual(len({(r["d"], r["y"]) for r in part}), 260)

    def test_official_defaults(self):
        _, adu, test = parse(["--method", "adu"])
        self.assertEqual(
            (adu.epochs, adu.shots, adu.batch_size, test.batch_size), (50, 8, 128, 100)
        )
        self.assertEqual((adu.lr, adu.domainloss_weight, adu.mmd_weight), (0.0025, 30, 10))
        args, ovdu, test = parse(["--method", "ovdu"])
        self.assertEqual((ovdu.epochs, ovdu.shots, ovdu.lr, test.batch_size), (10, 8, 1e-5, 64))
        self.assertEqual(
            (ovdu.lambda_pref, ovdu.m_confuse, ovdu.fisher_threshold), (0.5, 0.3, None)
        )
        self.assertEqual((adu.gamma, adu.class_seed), (ovdu.gamma, ovdu.class_seed))
        self.assertEqual(list(output_folders(args, ovdu)), [0.25, 0.5, 0.75, 1.0])
        self.assertFalse(adu.save_model or ovdu.save_model)

    def test_config_overrides(self):
        with TemporaryDirectory() as tmp:
            _, cfg, _ = parse(["--method", "ovdu", "--save-model"])
            self.assertTrue(cfg.save_model)
            train_path, test_path = Path(tmp) / "train.yaml", Path(tmp) / "test.yaml"
            train_path.write_text(yaml.safe_dump(vars(cfg)))
            test_path.write_text("batch_size: 32\nnum_workers: 0\nsave_predictions: false\n")
            _, cfg, test = parse(
                [
                    "--method",
                    "ovdu",
                    "--config",
                    str(train_path),
                    "--test-config",
                    str(test_path),
                    "--no-save-model",
                    "--gamma",
                    "0.5",
                    "--shots",
                    "4",
                ]
            )
            self.assertFalse(cfg.save_model or test.save_predictions)
            self.assertEqual((cfg.shots, cfg.gamma, test.batch_size), (4, [0.5], 32))

    def test_paper_settings(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.yaml"
            path.write_text("lambda_pref: 2\nm_confuse: 0.75\nfisher_threshold: 0.7\n")
            _, cfg, _ = parse(["--method", "ovdu", "--config", str(path)])
            self.assertEqual((cfg.lambda_pref, cfg.m_confuse, cfg.fisher_threshold), (2, 0.75, 0.7))
            for method, value in (
                ("adu", "mmd_weight: 0.5"),
                ("adu", "lr: 0.01"),
                ("adu", "epochs: 10"),
                ("ovdu", "batch_size: 32"),
                ("ovdu", "lambda_pref: 3"),
                ("ovdu", "m_confuse: 0.1"),
                ("ovdu", "fisher_threshold: 0.2"),
            ):
                path.write_text(value)
                with (
                    self.subTest(value=value),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse(["--method", method, "--config", str(path)])

    def test_adu_class_fractions(self):
        args, cfg, _ = parse(
            [
                "--method",
                "adu",
                "--class-fraction",
                "0.25",
                "0.5",
                "--class-seed",
                "7",
                "--shots",
                "2",
            ]
        )
        self.assertEqual((cfg.class_seed, cfg.shots), (7, 2))
        self.assertEqual([p.name for p in output_folders(args, cfg).values()], ["cf0.25", "cf0.5"])

    def test_no_save_and_summary(self):
        preds = {d: {"preds": np.array([0, 1]), "labels": np.array([0, 0])} for d in DOMAINS}
        with TemporaryDirectory() as tmp:
            args, cfg, test = parse(["--method", "adu", "--output", tmp])
            folder = output_folders(args, cfg)[1.0]
            folder.mkdir(parents=True)
            # A model without state_dict proves the no-save path never requests the weights.
            save_run(folder, args, cfg, test, object(), preds, {"H": 50.0})
            self.assertEqual(
                {p.name for p in folder.iterdir()}, {"predictions.npz", "metrics.json"}
            )
            self.assertEqual(
                json.loads((folder / "metrics.json").read_text())["metrics"]["H"], 50.0
            )
            self.assertEqual(next(rows(Path(tmp)))[-3:], [50, 50, 50])
        self.assertEqual(scores(dict(zip(DOMAINS, [100, 0, 0, 0])), "art"), (100, 0, 0))

    def test_reject_invalid_runs(self):
        for extra in (
            ["--method", "joint"],
            ["--method", "adu", "--shots", "-1"],
            ["--method", "ovdu", "--shots", "2"],
            ["--method", "adu", "--gamma", "0.3"],
            ["--method", "adu", "--gamma", "0.5", "0.5"],
            ["--method", "ovdu", "--gamma", "0.5", "0.5"],
            ["--method", "adu", "--test", "missing.pt"],
        ):
            with (
                self.subTest(extra=extra),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(extra)
