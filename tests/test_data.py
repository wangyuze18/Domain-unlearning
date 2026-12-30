"""Check support selection with the shared Office-Home loader, without weights or CUDA."""

import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data.dataloader import DomainUnlearningDataLoader
from data.officehome import DOMAINS, OfficeHome
from main import parse, seed_everything


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PIL import Image

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        for d, domain in enumerate(DOMAINS):
            for label in range(8):
                image = Image.new("RGB", (4, 4), (d * 60, label * 30, 0))
                for split in ("train", "val"):
                    folder = cls.root / "office_home_dg" / domain / split / f"class_{label}"
                    folder.mkdir(parents=True)
                    image.save(folder / "0.jpg")
                    if split == "train":
                        image.save(folder / "1.jpg")

    def load(self, method, *extra):
        _, cfg, test = parse(["--method", method, "--shots", "1", *extra])
        cfg.num_workers = test.num_workers = 0
        cfg.batch_size = 3  # Exercise short final batches and cycling on either side.
        return DomainUnlearningDataLoader(OfficeHome(self.root), cfg, test)

    def test_seed_controls_all_sampling(self):
        import torch

        def draw(seed):
            seed_everything(seed)
            return random.random(), np.random.rand(), torch.rand(1).item()

        self.assertEqual(draw(7), draw(7))
        self.assertNotEqual(draw(7), draw(0))
        a = self.load("adu", "--seed", "7")
        b = self.load("ovdu", "--seed", "7", "--forget", "real_world", "art")
        c = self.load("adu")
        self.assertEqual(a.support, b.support)
        self.assertNotEqual(a.support, c.support)
        self.assertEqual(a.training(0.5)[1]["seen"], b.training(0.5)[1]["seen"])
        self.assertNotEqual(a.training(0.5)[1]["seen"], c.training(0.5)[1]["seen"])
        order = list(a.training(1)[0].batch_sampler)
        self.assertEqual(order, list(a.training(1)[0].batch_sampler))
        self.assertNotEqual(order, list(c.training(1)[0].batch_sampler))

    def test_adapter_controls_domain_ids_without_folder_conventions(self):
        import torch
        from PIL import Image

        domains = ("west", "east", "north")
        # All domains share the same flat folder. Dictionary order also differs.
        rows = {}
        for domain in reversed(domains):
            rows[domain] = []
            for label in range(4):
                path = self.root / f"{domain}_{label}.png"
                Image.new("RGB", (4, 4)).save(path)
                rows[domain].append((path, label))
        dataset = SimpleNamespace(domains=domains, train=rows, classnames=["a", "b", "c", "d"])
        cfg = SimpleNamespace(
            forget=["north", "west"], shots=1, seed=0, num_workers=0, batch_size=4
        )
        test = SimpleNamespace(num_workers=0, batch_size=12)
        data = DomainUnlearningDataLoader(dataset, cfg, test)
        self.assertEqual(data.others, ["east"])
        loader, info = data.training(0.5)
        self.assertEqual((info["n_forget"], info["n_retain"]), (4, 2))
        batch = next(iter(loader))
        self.assertTrue(torch.equal(batch["forget"], batch["domain"] != 1))
        self.assertEqual(set(batch["label"].tolist()), set(info["seen"]))
        val = next(iter(data.test_loader))
        self.assertEqual(val["domain"].tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        outputs = data.predictions(list(range(12)), val["label"].tolist())
        self.assertEqual(list(outputs), list(domains))
        self.assertEqual(outputs["north"]["preds"].tolist(), [8, 9, 10, 11])

    def test_all_images_evaluated_once_regardless_of_batch_cycling(self):
        dataset = OfficeHome(self.root)
        # Deliberately unbalance the classes to catch truncation or oversampling.
        dataset.train["art"].pop()
        expected = {
            (path, label, i)
            for i, domain in enumerate(DOMAINS)
            for path, label in dataset.train[domain]
        }
        for method in ("adu", "ovdu"):
            _, cfg, test = parse(["--method", method, "--shots", "all", "--gamma", "1"])
            data = DomainUnlearningDataLoader(dataset, cfg, test)
            loader, info = data.training(cfg.gamma[0])
            self.assertEqual((info["n_forget"], info["n_retain"]), (23, 72))
            self.assertEqual(info["heldout"], [])
            self.assertCountEqual(loader.dataset.samples, expected)
            self.assertCountEqual(expected, data.test_loader.dataset.samples)
            self.assertEqual(info["evaluation_set"], "all")
            self.assertEqual(info["n_evaluation"], len(expected))
            self.assertEqual(info["evaluation_counts"], dict(zip(DOMAINS, [23, 24, 24, 24])))
            self.assertEqual(list(data.test_loader.sampler), list(range(len(expected))))
            with self.assertRaisesRegex(ValueError, "Prediction count"):
                data.predictions([], [])
            visited = {i for batch in loader.batch_sampler for i in batch}
            self.assertEqual(visited, set(range(len(expected))))
            subset, info = data.training(0.5)
            self.assertCountEqual(expected, data.test_loader.dataset.samples)
            self.assertCountEqual(
                subset.dataset.samples, [r for r in expected if r[1] in info["seen"]]
            )

    def test_shared_support_and_full_test_vocabulary(self):
        import torch

        adu, ovdu = self.load("adu"), self.load("ovdu")
        full = adu.test_loader.dataset.samples
        self.assertEqual(len(full), 96)
        for a, b in zip(adu.test_loader, ovdu.test_loader, strict=True):
            for key in ("img", "label", "domain"):
                self.assertTrue(torch.equal(a[key], b[key]))
        self.assertEqual({y for _, y, _ in full}, set(range(8)))
        self.assertEqual({d for _, _, d in full}, set(range(4)))
        previous = set()
        for gamma in (0.25, 0.5, 0.75, 1.0):
            mixed, metrics = adu.training(gamma)
            paired, other = ovdu.training(gamma)
            self.assertEqual(metrics, other)
            self.assertEqual(mixed.dataset.samples, paired.dataset.samples)
            self.assertEqual(adu.test_loader.dataset.samples, full)
            self.assertEqual(ovdu.test_loader.dataset.samples, full)
            self.assertTrue(set(mixed.dataset.samples) < set(full))
            seen = set(metrics["seen"])
            self.assertTrue(previous < seen)
            previous = seen
            self.assertEqual(len(seen), int(8 * gamma))
            self.assertEqual(set(metrics["heldout"]), set(range(8)) - seen)
            self.assertEqual({label for _, label, _ in mixed.dataset.samples}, seen)

    def test_few_shot_full_evaluation_keeps_all_images_for_every_fraction(self):
        from collections import Counter

        dataset = OfficeHome(self.root)
        # Vary group sizes, keeping at least 8 distinct paths in each domain and class.
        for d, domain in enumerate(DOMAINS):
            dataset.train[domain] = [
                (f"{domain}/{label}/{i}", label) for label in range(8) for i in range(9 + d)
            ]
        full = [(p, y, i) for i, d in enumerate(DOMAINS) for p, y in dataset.train[d]]
        previous = {}
        for method in ("adu", "ovdu"):
            _, cfg, test = parse(
                [
                    "--method",
                    method,
                    "--shots",
                    "8",
                    "--seed",
                    "42",
                    "--class-fraction",
                    "0.25",
                    "0.5",
                    "0.75",
                    "1",
                    "--forget",
                    "art",
                    "product",
                ]
            )
            data = DomainUnlearningDataLoader(dataset, cfg, test)
            for gamma in cfg.gamma:
                loader, meta = data.training(gamma)
                train = loader.dataset.samples
                self.assertEqual(meta["evaluation_set"], "all")
                self.assertEqual(meta["n_evaluation"], len(full))
                self.assertEqual(data.test_loader.dataset.samples, full)
                self.assertEqual(len(meta["seen"]), round(8 * gamma))
                self.assertEqual(
                    Counter((d, y) for _, y, d in train),
                    {(d, y): 8 for d in range(4) for y in meta["seen"]},
                )
                self.assertEqual(len(set(train)), len(train))
                self.assertTrue(set(train) < set(full))
                self.assertEqual(previous.setdefault(gamma, train), train)
                labels = [y for _, y, _ in full]
                outputs = data.predictions(labels, labels)
                for domain in DOMAINS:
                    self.assertEqual(set(outputs[domain]["labels"]), set(range(8)))

    def test_ovdu_resets_and_evaluates_once_per_fraction(self):
        import torch

        from data.mini_domainnet import MiniDomainNet
        from method.ovdu import run

        args, cfg, test = parse(
            [
                "--method",
                "ovdu",
                "--dataset",
                "mini_domainnet",
                "--forget",
                "clipart",
                "--device",
                "cpu",
                "--shots",
                "1",
                "--gamma",
                "0.25",
                "0.5",
                "0.75",
                "1",
            ]
        )
        test.batch_size, test.num_workers = 128, 0
        dataset = OfficeHome(self.root)
        dataset.domains = MiniDomainNet.domains
        dataset.train = dict(zip(dataset.domains, dataset.train.values(), strict=True))
        data = DomainUnlearningDataLoader(dataset, cfg, test)
        model = torch.nn.Module()
        model.visual = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.visual.weight)
        passes = []
        thresholds = []

        def logits(images):
            value = int(model.visual.weight.item())
            passes.append(value)
            scores = torch.zeros(len(images), len(data.classnames))
            scores[:, value] = 1
            return scores

        def train(model, loader, text, cfg, device, *, threshold):
            self.assertEqual(model.visual.weight.item(), 0)
            thresholds.append(threshold)
            torch.nn.init.constant_(model.visual.weight, len(thresholds))
            return [], 0.75, 0.25

        runs = ((g, None, *data.training(g)) for g in data.cfg.gamma)
        with (
            patch("method.ovdu.model.load_clip", return_value=(model, None, logits)) as load,
            patch("method.ovdu.tms.train_tms", side_effect=train),
        ):
            results = list(run(args, data, None, runs))
        load.assert_called_once_with(args.weights, data.classnames, "cpu", "ViT-B-16-quickgelu")
        self.assertEqual(thresholds, [0.3, 0.5, 0.5, 0.5])
        self.assertEqual([meta["threshold"] for _, _, _, meta in results], thresholds)
        self.assertEqual(passes, [1, 2, 3, 4])
        for gamma, _, preds, meta in results:
            self.assertEqual(sum(len(p["labels"]) for p in preds.values()), 96)
            self.assertEqual(meta["partitions"]["unseen"] is None, gamma == 1)
            self.assertEqual(meta["pooled"]["F"], 12.5)
            self.assertEqual(meta["pooled"]["R"], 12.5)

    def test_new_officehome_layout_without_partitions(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            for d in DOMAINS:
                folder = Path(tmp) / "office_home_dg" / d / "chair"
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(folder / "img.png")
            ds = OfficeHome(tmp)
            _, cfg, ev = parse(["--method", "ovdu"])
            dm = DomainUnlearningDataLoader(ds, cfg, ev)
            loader, metadata = dm.training(1.0)
            self.assertEqual(metadata["n_evaluation"], 4)
            self.assertCountEqual(dm.test_loader.dataset.samples, loader.dataset.samples)
            with self.assertRaisesRegex(ValueError, "Labels"):
                dm.predictions([0] * 4, [1] * 4)

    def test_retest_legacy_checkpoints_uses_every_image(self):
        from main import load_checkpoint

        _, cfg, _ = parse(["--method", "ovdu", "--shots", "1", "--gamma", "0.5"])
        args, _, _ = parse(["--model", __file__, "--evaluation"])
        for old in (None, "holdout", "train", "all"):
            train = dict(vars(cfg))
            train.pop("model")
            if old is None:
                train.pop("evaluation_set")
            else:
                train["evaluation_set"] = old
            saved = {"method": "ovdu", "train": train, "state_dict": {}}
            with patch("torch.load", return_value=saved):
                restored, ev, _ = load_checkpoint(args)
            self.assertEqual(restored.evaluation_set, "all")
            self.assertEqual(restored.model, "ViT-B-16-quickgelu")
            data = DomainUnlearningDataLoader(OfficeHome(self.root), restored, ev)
            _, _, meta = data.split(0.5)
            self.assertEqual(meta["n_evaluation"], 96)
            self.assertEqual(meta["n_forget"] + meta["n_retain"], 16)

    def test_joint_batches_and_fisher_replay(self):
        import torch

        from method.ovdu.fisher import fisher_views

        for domains in (["art"], ["product", "art"], ["art", "clipart", "real_world"]):
            with self.subTest(domains=domains):
                adu = self.load("adu", "--forget", *domains)
                ovdu = self.load("ovdu", "--forget", *reversed(domains))
                self.assertEqual(ovdu.others, [d for d in DOMAINS if d not in domains])
                mixed, metrics = adu.training(0.5)
                paired, other = ovdu.training(0.5)
                self.assertEqual(metrics, other)
                self.assertEqual(mixed.dataset.samples, paired.dataset.samples)
                self.assertEqual(metrics["n_forget"], 4 * len(domains))
                self.assertEqual(metrics["n_retain"], 4 * len(ovdu.others))
                with fisher_views(paired) as (f, r):
                    forget, retain = list(f), list(r)
                self.assertEqual(sum(len(y) for _, y in forget), metrics["n_forget"])
                self.assertEqual(sum(len(y) for _, y in retain), metrics["n_retain"])
                targets = torch.tensor([DOMAINS.index(d) for d in domains])
                for epoch in range(2):
                    for step, (a, b) in enumerate(zip(mixed, paired, strict=True)):
                        for key in ("img", "label", "domain", "forget"):
                            self.assertTrue(torch.equal(a[key], b[key]))
                        if epoch == 0:
                            xf, yf = forget[step % len(forget)]
                            xr, yr = retain[step % len(retain)]
                            self.assertTrue(torch.equal(b["img"], torch.cat((xf, xr))))
                            self.assertTrue(torch.equal(b["label"], torch.cat((yf, yr))))
                            mask = torch.isin(b["domain"], targets)
                            self.assertTrue(torch.equal(mask, b["forget"]))
                            self.assertTrue(mask[: len(yf)].all())
                            self.assertFalse(mask[len(yf) :].any())

    def test_fisher_threshold(self):
        from method.ovdu.fisher import fisher_threshold

        for domains in (["real_world"], ["art"], ["art", "real_world"], ["clipart", "product"]):
            _, cfg, _ = parse(["--method", "ovdu", "--forget", *domains])
            self.assertEqual(fisher_threshold(cfg), 0.15 if domains == ["real_world"] else 0.3)
            cfg.fisher_threshold = 0.7
            self.assertEqual(fisher_threshold(cfg), 0.7)

    def test_lur_visual_reset_and_checkpoint(self):
        from copy import deepcopy

        import torch
        from torch import nn

        from method.lur import run
        from method.lur.model import VisualLUR

        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Linear(3, 4)
                self.proj = nn.Parameter(torch.randn(4, 3))

            def forward(self, images):
                return self.stem(images.mean((2, 3))) @ self.proj

        data = self.load("lur", "--forget", "art", "product", "real_world")
        data.cfg.epochs = 1

        def runs(fractions):
            for gamma in fractions:
                yield gamma, None, *data.training(gamma)

        args, _, _ = parse(["--method", "lur", "--device", "cpu"])
        seed_everything(7)
        initial = VisualLUR(Vision(), torch.nn.functional.normalize(torch.randn(8, 3), dim=-1))
        with patch("method.lur.model.load_clip", side_effect=lambda *args: deepcopy(initial)):
            _, trained = list(run(args, data, None, runs([0.5, 1.0])))
            _, model, pred, metrics = trained
            self.assertEqual(metrics["editable"], "visual")
            self.assertFalse(torch.equal(model.visual.stem.weight, initial.visual.stem.weight))
            self.assertFalse(torch.equal(model.visual.proj, initial.visual.proj))
            self.assertIsNone(metrics["partitions"]["unseen"])
            self.assertEqual(metrics["pooled"], metrics["partitions"]["seen"])
            _, alone, _, _ = next(run(args, data, None, runs([1.0])))
            torch.testing.assert_close(alone.state_dict(), model.state_dict(), rtol=0, atol=0)
            _, loaded, restored, info = next(run(args, data, model.state_dict(), runs([1.0])))
            torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
            self.assertIn("pooled", info)
            self.assertNotIn("scale", loaded.state_dict())
            scaled = {**model.state_dict(), "scale": torch.tensor(100.0)}
            _, previous, _, _ = next(run(args, data, scaled, runs([1.0])))
            torch.testing.assert_close(previous.state_dict(), model.state_dict(), rtol=0, atol=0)
            legacy = {"proj": model.visual.proj, "text": model.text, "scale": scaled["scale"]}
            _, old, _, old_info = next(run(args, data, legacy, runs([1.0])))
            self.assertEqual(old_info["editable"], "visual.proj")
            torch.testing.assert_close(old.visual.stem.weight, initial.visual.stem.weight)
            torch.testing.assert_close(old.visual.proj, model.visual.proj)
        self.assertNotIn("history", info)
        for d in DOMAINS:
            np.testing.assert_array_equal(pred[d]["preds"], restored[d]["preds"])
