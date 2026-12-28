"""Fast configuration, split and output checks. No GPU or upstream checkout needed."""

import io
import json
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml

from data.common import default_seed
from data.dataloader import split_rows
from data.officehome import DOMAINS, parse_name, prepare
from main import checkpoint_path, output_folders, parse, save_run
from summarize import rows, scores


class ProtocolTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(parse_name("folder/Real World/Alarm_Clock/xxx.jpg"), (3, "Alarm_Clock"))
        data = [
            {"d": d, "y": c, "name": f"{d}/{c}/{i}"}
            for d in range(4)
            for c in range(65)
            for i in range(6)
        ]
        data.append({"d": 2, "y": 18, "name": "duplicate"})
        duplicates = {"duplicate": "0/0/1"}
        split_rows(data, default_seed(), 0.2, duplicates=duplicates)
        train, test = ([r for r in data if r["test"] == flag] for flag in (False, True))
        self.assertTrue({"duplicate", "0/0/1"} <= {r["name"] for r in train})
        for part in (train, test):
            self.assertEqual(len({(r["d"], r["y"]) for r in part}), 260)
        original = [r["test"] for r in data]
        split_rows(data, 11, 0.2, duplicates=duplicates)
        self.assertNotEqual(original, [r["test"] for r in data])
        split_rows(data, default_seed(), 0.2, duplicates=duplicates)
        self.assertEqual(original, [r["test"] for r in data])

    def test_prepare_repacked_dataset_and_reuse_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "repacked.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for domain in DOMAINS:
                    for label in range(65):
                        for i in range(3):
                            name = f"custom/{domain}/class_{label:02d}/{i}.JPG"
                            # Equal sizes alone do not imply duplicate contents.
                            z.writestr(name, f"{DOMAINS.index(domain)}{label:02d}{i}".encode())
                z.writestr("custom/clipart/class_01/copy.png", b"0000")
            prepare(archive, root, seed=7)
            manifest = root / "manifest.json"
            saved = json.loads(manifest.read_text())
            self.assertEqual(set(saved), {"seed", "test_fraction", "domains", "classes", "rows"})
            rows = saved["rows"]
            self.assertEqual(len(rows), 781)
            self.assertEqual(sum(row["test"] for row in rows), 260)
            self.assertEqual(set(rows[0]), {"d", "y", "name", "test"})
            self.assertFalse(rows[0]["test"])
            self.assertFalse(next(r["test"] for r in rows if r["name"].endswith("copy.png")))
            # An earlier run may have used a different ordering of the same candidates.
            for row in rows[1:3]:
                row["test"] = not row["test"]
                src = "train" if row["test"] else "val"
                dst = "val" if row["test"] else "train"
                folder = root / "office_home_dg" / "art"
                path = Path("class_00") / Path(row["name"]).name
                (folder / src / path).rename(folder / dst / path)
            manifest.write_text(json.dumps(saved))
            prepare(archive, root, seed=7)
            self.assertEqual(json.loads(manifest.read_text()), saved)

    def test_official_defaults(self):
        _, adu, test = parse(["--method", "adu"])
        self.assertEqual((adu.epochs, adu.shots, adu.batch_size, test.batch_size), (50, 8, 64, 64))
        self.assertEqual((adu.lr, adu.domainloss_weight, adu.mmd_weight), (0.0025, 30, 10))
        self.assertEqual(
            (adu.momentum, adu.weight_decay, adu.warmup_epochs, adu.warmup_lr),
            (0.9, 5e-4, 1, 1e-5),
        )
        args, ovdu, test = parse(["--method", "ovdu"])
        self.assertEqual((ovdu.epochs, ovdu.shots, ovdu.lr, test.batch_size), (10, 8, 1e-5, 64))
        self.assertEqual(
            (ovdu.lambda_pref, ovdu.m_confuse, ovdu.fisher_threshold), (0.5, 0.3, None)
        )
        self.assertEqual((default_seed(), adu.seed, ovdu.seed), (0, 0, 0))
        self.assertEqual(adu.gamma, ovdu.gamma)
        for cfg in (adu, ovdu):
            self.assertEqual(cfg.forget, ["art"])
            self.assertNotIn("class_seed", vars(cfg))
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
                ("adu", "momentum: 0.5"),
                ("adu", "weight_decay: 0.01"),
                ("adu", "warmup_epochs: 2"),
                ("adu", "warmup_lr: 0.001"),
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

    def test_global_seed_and_joint_domains(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.yaml"
            for method in ("adu", "ovdu"):
                base = ["--method", method, "--config", str(path)]
                path.write_text("forget: [real_world, art]\nseed: 19\n")
                args, cfg, _ = parse(base)
                self.assertEqual((cfg.forget, cfg.seed), (["art", "real_world"], 19))
                self.assertEqual(
                    output_folders(args, cfg)[1],
                    Path("outputs") / method / "art+real_world" / "n8_seed19" / "cf1",
                )
                _, cfg, _ = parse(base + ["--forget", "product", "clipart", "--seed", "0"])
                self.assertEqual((cfg.forget, cfg.seed), (["clipart", "product"], 0))
                path.write_text("forget: clipart\n")
                args, cfg, _ = parse(base)
                self.assertEqual(cfg.forget, ["clipart"])
                self.assertEqual(output_folders(args, cfg)[1].parents[1].name, "clipart")

    def test_invalid_yaml_domains_and_seeds(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.yaml"
            for setting in (
                "forget: []",
                "forget: null",
                "forget: [art, photo]",
                "forget: [art, art]",
                "forget: [art, clipart, product, real_world]",
                "seed: true",
                "seed: -1",
                "seed: 4294967296",
                "class_seed: 5",
            ):
                path.write_text(setting)
                with (
                    self.subTest(setting=setting),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse(["--method", "ovdu", "--config", str(path)])

    def test_adu_class_fractions(self):
        args, cfg, _ = parse(
            [
                "--method",
                "adu",
                "--class-fraction",
                "0.25",
                "0.5",
                "--seed",
                "7",
                "--shots",
                "2",
            ]
        )
        self.assertEqual((cfg.seed, cfg.shots), (7, 2))
        self.assertEqual([p.name for p in output_folders(args, cfg).values()], ["cf0.25", "cf0.5"])

    def test_model_layout_and_optimizer_steps(self):
        history = [{"steps": 7}, {"steps": 3}]
        for method in ("adu", "ovdu", "lur"):
            args, cfg, _ = parse(
                ["--method", method, "--gamma", "0.25", "--forget", "product", "art"]
            )
            self.assertEqual(args.weights, Path("pretrain/clip-ViT-B-16/ViT-B-16.pt"))
            path = checkpoint_path(args, cfg, history)
            self.assertEqual(path.parts[:2], ("models", method))
            self.assertEqual(len(path.parts), 4)
            self.assertTrue(path.parts[2].startswith("art+product_n8_seed0_cf0.25_"))
            self.assertIn(f"lr-{cfg.lr}", path.parts[2])
            self.assertEqual(path.name, "checkpoints_step_10.py")
            cfg.gamma = [1.0]
            self.assertNotEqual(checkpoint_path(args, cfg, history), path)

    def test_save_target_is_separate_from_results(self):
        preds = {d: {"preds": np.array([0]), "labels": np.array([0])} for d in DOMAINS}
        with TemporaryDirectory() as tmp, patch("torch.save") as save:
            root = Path(tmp)
            args, cfg, test = parse(
                [
                    "--method",
                    "ovdu",
                    "--save-model",
                    "--gamma",
                    "1",
                    "--model-root",
                    str(root / "models"),
                    "--output",
                    str(root / "results"),
                ]
            )
            folder = output_folders(args, cfg)[1.0]
            folder.mkdir(parents=True)
            metrics = {"history": [{"steps": 17}]}
            model = Mock()
            model.state_dict.return_value = {}
            save_run(folder, args, cfg, test, model, preds, metrics)
            save.assert_called_once()
            path = save.call_args.args[1]
            self.assertEqual(path.relative_to(root).parts[:2], ("models", "ovdu"))
            self.assertEqual(path.name, "checkpoints_step_17.py")
            report = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(report["saved_checkpoint"], str(path))
            self.assertFalse(path.exists())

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

    def test_joint_summary_and_legacy_report(self):
        accuracy = dict(zip(DOMAINS, [0, 50, 50, 100]))
        with TemporaryDirectory() as tmp:
            args, cfg, _ = parse(
                ["--method", "ovdu", "--output", tmp, "--forget", "clipart", "art", "--gamma", "1"]
            )
            folder = output_folders(args, cfg)[1]
            folder.mkdir(parents=True)
            report = {"method": args.method, "train": vars(cfg), "accuracy": accuracy}
            path = folder / "metrics.json"
            path.write_text(json.dumps(report))
            row = next(rows(Path(tmp)))
            self.assertEqual(row[1], "art+clipart")
            self.assertEqual(row[-3:], [25, 75, 75])
            report["train"]["forget"] = "art"
            path.write_text(json.dumps(report))
            row = next(rows(Path(tmp)))
            self.assertEqual(row[1], "art")
            self.assertEqual(row[-3:], list(scores(accuracy, "art")))

    def test_reject_invalid_runs(self):
        for extra in (
            [],
            ["--evaluation"],
            ["--model", __file__],
            ["--model", __file__, "--evaluation", "--seed", "1"],
            ["--model", __file__, "--evaluation", "--save-model"],
            ["--method", "joint"],
            ["--method", "adu", "--shots", "-1"],
            ["--method", "adu", "--forget", "art", "art"],
            ["--method", "ovdu", "--forget", *DOMAINS],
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
