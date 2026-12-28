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
        dataset = SimpleNamespace(
            domains=domains, train=rows, val=rows, classnames=["a", "b", "c", "d"]
        )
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

    def test_shared_support_and_full_test_vocabulary(self):
        import torch

        adu, ovdu = self.load("adu"), self.load("ovdu")
        a, b = next(iter(adu.test_loader)), next(iter(ovdu.test_loader))
        for key in ("img", "label", "domain"):
            self.assertTrue(torch.equal(a[key], b[key]))
        self.assertEqual(set(a["label"].tolist()), set(range(8)))
        self.assertEqual(set(a["domain"].tolist()), set(range(4)))
        previous = set()
        for gamma in adu.cfg.gamma:
            mixed, metrics = adu.training(gamma)
            paired, other = ovdu.training(gamma)
            self.assertEqual(metrics, other)
            self.assertEqual(mixed.dataset.samples, paired.dataset.samples)
            seen = set(metrics["seen"])
            self.assertTrue(previous < seen)
            previous = seen
            self.assertEqual(len(seen), int(8 * gamma))
            self.assertEqual(set(metrics["heldout"]), set(range(8)) - seen)
            self.assertEqual({label for _, label, _ in mixed.dataset.samples}, seen)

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
        initial = VisualLUR(Vision(), torch.randn(8, 3), torch.tensor(1.0))
        with patch("method.lur.model.load_clip", side_effect=lambda *args: deepcopy(initial)):
            _, trained = list(run(args, data, None, runs([0.5, 1.0])))
            _, model, pred, metrics = trained
            self.assertEqual(metrics["editable"], "visual")
            self.assertFalse(torch.equal(model.visual.stem.weight, initial.visual.stem.weight))
            self.assertFalse(torch.equal(model.visual.proj, initial.visual.proj))
            self.assertIsNone(metrics["primary_quantities"]["A_f_unseen"])
            _, alone, _, _ = next(run(args, data, None, runs([1.0])))
            torch.testing.assert_close(alone.state_dict(), model.state_dict(), rtol=0, atol=0)
            _, loaded, restored, info = next(run(args, data, model.state_dict(), runs([1.0])))
            torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
            legacy = {"proj": model.visual.proj, "text": model.text, "scale": model.scale}
            _, old, _, old_info = next(run(args, data, legacy, runs([1.0])))
            self.assertEqual(old_info["editable"], "visual.proj")
            torch.testing.assert_close(old.visual.stem.weight, initial.visual.stem.weight)
            torch.testing.assert_close(old.visual.proj, model.visual.proj)
        self.assertNotIn("history", info)
        for d in DOMAINS:
            np.testing.assert_array_equal(pred[d]["preds"], restored[d]["preds"])
