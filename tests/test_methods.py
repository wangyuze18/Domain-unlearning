"""Public method entries and the joint seen/unseen evaluation contract."""

import importlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from method import METHODS, adu, get_method, lur, ovdu
from method.evaluation import config_metrics
from data.officehome import DOMAINS
from main import load_checkpoint, main, parse


class RegistryTests(unittest.TestCase):
    def test_public_entry_points(self):
        root = Path(__file__).resolve().parents[1] / "method"
        self.assertEqual(METHODS, {"adu": adu.run, "ovdu": ovdu.run, "lur": lur.run})
        for name, run in METHODS.items():
            args, cfg, _ = parse(["--method", name, "--no-save-model"])
            self.assertFalse(cfg.save_model)
            self.assertIs(get_method(args.method), run)
            entry = importlib.import_module(f"method.{name}")
            self.assertEqual(Path(entry.__file__).resolve(), root / f"{name}.py")
            model = importlib.import_module(f"method.{name}.model")
            self.assertEqual(Path(model.__file__).resolve(), root / name / "model.py")
        with self.assertRaises(ValueError):
            get_method("unknown")

    def test_evaluation_dispatch_from_checkpoint(self):
        for name in METHODS:
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                _, cfg, _ = parse(["--method", name, "--gamma", "0.5", "--save-model"])
                state = {"text": "stub"}
                checkpoint = {"method": name, "train": vars(cfg), "state_dict": state}
                seen = []

                def run(args, data, restored, runs):
                    self.assertIs(restored, state)
                    for gamma, folder, loader, metrics in runs:
                        self.assertIsNone(loader)
                        seen.append((args.method, gamma))
                        predictions = {
                            d: {"labels": np.array([0]), "preds": np.array([0])} for d in DOMAINS
                        }
                        yield gamma, None, predictions, metrics

                with (
                    patch("torch.load", return_value=checkpoint) as load,
                    patch("torch.save") as save,
                    patch("data.officehome.load_splits", return_value=({}, {}, [])),
                    patch("data.dataloader.DomainUnlearningDataLoader") as dataset,
                    patch.dict(METHODS, {name: run}),
                ):
                    (root / "office_home_dg").mkdir()
                    dataset.return_value.split.return_value = ([], [], {})
                    main(
                        [
                            "--model",
                            __file__,
                            "--evaluation",
                            "--data",
                            tmp,
                            "--device",
                            "cpu",
                            "--weights",
                            __file__,
                            "--output",
                            str(root / "metrics"),
                        ]
                    )
                    load.assert_called_once_with(
                        Path(__file__), map_location="cpu", weights_only=True
                    )
                    save.assert_not_called()
                    dataset.return_value.training.assert_not_called()
                self.assertEqual(seen, [(name, 0.5)])

    def test_invalid_checkpoint_cannot_start_training(self):
        args, _, _ = parse(["--model", __file__, "--evaluation"])
        for checkpoint in (
            {},
            {"method": "other"},
            {"method": "ovdu", "train": {}, "state_dict": None},
        ):
            with patch("torch.load", return_value=checkpoint), self.assertRaises(ValueError):
                load_checkpoint(args)

    def test_missing_weights(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "office_home_dg").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "missing.pt"):
                main(
                    [
                        "--method",
                        "adu",
                        "--device",
                        "cpu",
                        "--data",
                        tmp,
                        "--weights",
                        str(Path(tmp) / "missing.pt"),
                    ]
                )

    def test_python_main_uses_registry_without_saving_weights(self):
        seen = []

        def run(args, data, state, runs):
            self.assertIsNone(state)
            for gamma, folder, loader, metrics in runs:
                seen.append((args.method, gamma))
                predictions = {
                    d: {"labels": np.array([0]), "preds": np.array([0])} for d in DOMAINS
                }
                yield gamma, None, predictions, metrics

        with (
            TemporaryDirectory() as tmp,
            patch.dict(METHODS, {"ovdu": run}),
            patch("data.officehome.load_splits", return_value=({}, {}, [])),
            patch("data.dataloader.DomainUnlearningDataLoader") as dataset,
        ):
            (Path(tmp) / "office_home_dg").mkdir()
            dataset.return_value.training.return_value = (None, {})
            main(
                [
                    "--method",
                    "ovdu",
                    "--device",
                    "cpu",
                    "--gamma",
                    "0.25",
                    "--data",
                    tmp,
                    "--weights",
                    __file__,  # The stub method never opens the input file.
                    "--output",
                    tmp,
                    "--no-save-model",
                ]
            )
            self.assertEqual(seen, [("ovdu", 0.25)])
            self.assertEqual(len(list(Path(tmp).rglob("metrics.json"))), 1)
            self.assertFalse(list(Path(tmp).rglob("*.pt")))
            self.assertFalse(list(Path(tmp).rglob("checkpoints_step_*.py")))


class EvaluationTests(unittest.TestCase):
    def test_domain_weighting_and_selectivity(self):
        outputs, baseline = {}, {}
        for d, labels, preds in zip(
            DOMAINS, ([0, 1], [0, 0, 0, 1], [0, 1], [0, 1]), ([1, 0], [0, 0, 0, 0], [0, 0], [0, 1])
        ):
            outputs[d] = {"labels": np.array(labels), "preds": np.array(preds)}
            baseline[d] = {"labels": np.array(labels), "preds": np.array(labels)}
        result = config_metrics(outputs, baseline, DOMAINS[:2], DOMAINS[2:], [0], [1])
        values = result["primary_quantities"]
        self.assertEqual(
            (values["A_f_seen"], values["A_f_unseen"], values["A_f_all"]), (0.5, 0, 0.375)
        )
        self.assertEqual(
            (values["A_r_seen"], values["A_r_unseen"], values["A_r_all"]), (1, 0.5, 0.75)
        )
        derived = result["derived_quantities"]
        self.assertAlmostEqual(derived["H_seen"], 2 / 3)
        self.assertAlmostEqual(derived["H_seen_old"], 0.6)
        self.assertEqual((derived["gap_f"], derived["gap_r"]), (0.5, 0.5))
        self.assertEqual(
            (derived["S_seen"], derived["S_unseen"], derived["S_ratio"]), (0.5, 0.5, 1)
        )

    def test_undefined_partitions_and_zero_denominator(self):
        data = {
            d: {"labels": np.array([0]), "preds": np.array([int(d != DOMAINS[0])])} for d in DOMAINS
        }
        result = config_metrics(data, data, DOMAINS[:1], DOMAINS[1:], [0], [])
        for block in result.values():
            for key, value in block.items():
                if "unseen" in key or key in ("gap_f", "gap_r", "S_ratio"):
                    self.assertIsNone(value, key)
        self.assertEqual(result["derived_quantities"]["H_all"], 0)
