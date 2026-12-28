"""CPU regression checks for the native training loop, with no CLIP weights."""

import csv
import math
import unittest
from collections import OrderedDict
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from officehome import DOMAINS
from train import parse, seed_everything

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    find_spec("torchvision") and (ROOT / "method/adu/clip").is_dir(),
    "requires torchvision and the ADU CLIP source",
)
class ADUTests(unittest.TestCase):
    def test_sgd_schedule(self):
        import torch

        from method.official_adu import optimizer_and_scheduler

        _, cfg, _ = parse(["--method", "adu"])
        optimizer, scheduler = optimizer_and_scheduler(torch.nn.Linear(2, 2), cfg)
        self.assertIsInstance(optimizer, torch.optim.SGD)
        group = optimizer.param_groups[0]
        self.assertEqual((group["momentum"], group["weight_decay"]), (0.9, 5e-4))
        self.assertFalse(group["nesterov"])
        for epoch in range(50):
            expected = (
                1e-5 if epoch == 0 else 0.0025 * (1 + math.cos((epoch - 1) * math.pi / 50)) / 2
            )
            self.assertAlmostEqual(group["lr"], expected, places=15)
            optimizer.step()
            scheduler.step()

    def test_adu_update(self):
        import torch
        import torch.nn.functional as F
        from torch import nn

        from method.official_adu import VisualADU, train_adu

        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(4, 6)
                self.VPT = nn.Parameter(torch.zeros(6))
                self.cross_attn = nn.Linear(6, 3)

            def forward(self, x):
                return self.cross_attn(self.base(x) + self.VPT), None

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = Vision()
                self.logit_scale = nn.Parameter(torch.tensor(1.0))

            def encode_text(self, tokens):
                return torch.eye(len(tokens))

        _, cfg, _ = parse(["--method", "adu", "--forget", "art", "product"])
        cfg.epochs = 1
        seed_everything(cfg.seed)
        model = VisualADU(Backbone(), ["dog", "cat", "horse"])
        self.assertFalse(model.image_encoder.base.weight.requires_grad)
        self.assertTrue(model.image_encoder.VPT.requires_grad)
        self.assertTrue(model.image_encoder.cross_attn.weight.requires_grad)
        self.assertEqual(model.domain_classifier.out_features, 12)

        # Independent reference for a single mixed batch, including a singleton domain.
        reference = deepcopy(model)
        x = torch.randn(7, 4)
        y = torch.tensor([1, 2, 0, 1, 2, 0, 1])
        d = torch.tensor([0, 0, 1, 1, 2, 2, 3])
        forget = (d == 0) | (d == 2)
        logits, head = reference(x)
        prob = logits[forget].softmax(dim=1)
        entropy = -(prob * (prob + 1e-5).log()).sum(dim=1).mean()
        mmd = 0
        for a, b in ((0, 1), (0, 2), (1, 2)):
            pair = torch.cat((head[d == a], head[d == b]))
            distance = torch.cdist(pair, pair)
            sigma = distance[:2, 2:].detach().median()
            gram = torch.exp(-distance.square() / (2 * sigma.square()))
            mmd += gram[:2, :2].mean() + gram[2:, 2:].mean() - 2 * gram[:2, 2:].mean()
        loss = F.cross_entropy(logits[~forget], y[~forget]) - entropy
        loss += 30 * F.cross_entropy(head, d) - 10 * (mmd / 3)
        loss.backward()
        torch.optim.SGD(reference.parameters(), lr=1e-5, momentum=0.9, weight_decay=5e-4).step()

        history = train_adu(model, [{"img": x, "label": y, "domain": d}], cfg, "cpu")
        self.assertAlmostEqual(history[0]["L_total"], loss.item(), places=4)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)

    def test_sample_weighted_metrics_and_csv(self):
        from method.official_adu import evaluate

        predictions = {
            d: {"preds": np.array(pred), "labels": np.zeros(len(pred))}
            for d, pred in zip(DOMAINS, ([0], [0, 0, 1], [1, 1, 1], [0]))
        }
        with TemporaryDirectory() as tmp:
            scores = evaluate(predictions, ["art", "product"], Path(tmp))
            self.assertEqual(scores, {"A": 75.0, "F": 75.0, "H": 75.0})
            with (Path(tmp) / "adu.csv").open(newline="") as src:
                rows = list(csv.reader(src))
            self.assertEqual(rows[0], ["", "art product "])
            self.assertEqual(rows[-1], ["Specific Acc.", "(100.000, 0.000)"])


@unittest.skipUnless(
    find_spec("torchvision") and find_spec("open_clip") and (ROOT / "method/ovdu/OVDU").is_dir(),
    "requires OpenCLIP, torchvision and the OVDU source",
)
class OVDUTests(unittest.TestCase):
    def test_native_update_matches_upstream_tms(self):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        from method.data import PairedBatches
        from method.official_ovdu import MODEL, fisher_views, train_tms
        from method.ovdu.OVDU.TMS import tms

        class TinyCLIP(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.Sequential(
                    OrderedDict(
                        [
                            ("input", nn.Linear(4, 12)),
                            ("ln_post", nn.LayerNorm(12)),
                            ("proj", nn.Linear(12, 3)),
                        ]
                    )
                )

            def encode_image(self, x):
                return self.visual(x)

        _, cfg, _ = parse(["--method", "ovdu", "--forget", "art", "clipart", "product"])
        cfg.epochs, cfg.fisher_threshold = 1, 0.3
        seed_everything(cfg.seed)
        model = TinyCLIP()
        reference = deepcopy(model)
        samples = [{"img": torch.randn(4), "label": i % 3, "domain": i // 5} for i in range(20)]
        rng = torch.Generator().manual_seed(cfg.seed)
        loader = DataLoader(samples, batch_sampler=PairedBatches(15, 5, 4, rng), generator=rng)

        def sequential(side):
            images, labels = zip(*side)
            dataset = TensorDataset(torch.cat(images), torch.cat(labels))
            return DataLoader(dataset, batch_size=4)

        with fisher_views(loader, cfg.forget) as (forget, retain):
            f, r = sequential(forget), sequential(retain)
        cfg.model, cfg.ce_only = MODEL, False
        text = torch.eye(3)
        expected = tms.train(reference, f, r, text, cfg, "cpu")
        actual = train_tms(model, loader, text, cfg, "cpu")
        self.assertEqual(actual, expected)
        self.assertEqual(actual[1:], (0.25, 0.75))
        for name, param in model.state_dict().items():
            torch.testing.assert_close(param, reference.state_dict()[name], rtol=0, atol=0)
