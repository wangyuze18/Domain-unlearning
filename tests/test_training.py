"""CPU regression checks for the native training loop, with no CLIP weights."""

import csv
import math
import unittest
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data.officehome import DOMAINS
from main import parse, seed_everything


class ADUTests(unittest.TestCase):
    def test_sgd_schedule(self):
        import torch

        from method.adu.training import optimizer_and_scheduler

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

    def test_prompted_vit(self):
        import torch

        from method.adu.model import PromptedViT

        seed_everything(0)
        model = PromptedViT(width=64, layers=10, patch_size=2, grid_size=3, output_dim=8)
        for key, param in model.named_parameters():
            param.requires_grad_("VPT" in key or "cross_attn" in key)
        prompts = [k for k, p in model.named_parameters() if "VPT" in k]
        self.assertEqual(len(prompts), 9)
        self.assertIn("transformer.resblocks.8.VPT_shallow", prompts)
        self.assertIn("transformer.resblocks.8.cross_attn.ffn.net.0.weight", model.state_dict())
        cls, patches = model(torch.randn(2, 3, 6, 6))
        self.assertEqual(cls.shape, (2, 8))
        self.assertEqual(patches.shape, (2, 9 + 8, 8))
        cls.square().mean().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            else:
                self.assertIsNone(param.grad)

    def test_adu_update(self):
        import torch
        import torch.nn.functional as F
        from torch import nn

        from method.adu.model import VisualADU
        from method.adu.training import train_adu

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
        model = VisualADU(Backbone(), ["dog", "cat", "horse"], num_domains=4)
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

        history = train_adu(
            model, [{"img": x, "label": y, "domain": d, "forget": forget}], cfg, "cpu"
        )
        self.assertAlmostEqual(history[0]["L_total"], loss.item(), places=4)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)

    def test_sample_weighted_metrics_and_csv(self):
        from method.adu.evaluation import evaluate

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


class OVDUTests(unittest.TestCase):
    def test_tms_class_edge_cases(self):
        import torch
        import torch.nn.functional as F

        from method.ovdu.tms import tms_loss

        anchors = torch.eye(2, requires_grad=True)
        positives = torch.flip(anchors, dims=(0,))
        forget = torch.eye(2, requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long)
        # All matching pairs, then no matching pairs.
        same = tms_loss(anchors, positives, forget, labels, labels, 0.3)
        other = tms_loss(anchors, positives, forget, labels, labels + 1, 0.3)
        torch.testing.assert_close(same, F.softplus(0.1 * torch.eye(2)).mean())
        torch.testing.assert_close(other, F.softplus(torch.tensor(-0.07)))
        (same + other).backward()
        self.assertTrue(torch.isfinite(forget.grad).all())

    def test_fisher_limit_and_empty_mask(self):
        import torch
        from torch import nn

        from method.ovdu.fisher import compute_fisher, fisher_mask

        class Encoder(nn.Linear):
            def encode_image(self, images):
                return self(images)

        seed_everything(0)
        model = Encoder(4, 3)
        batch = torch.randn(2, 4), torch.tensor([0, 1])
        text = torch.eye(3)
        once = compute_fisher(model, [batch], text, "cpu")
        many = compute_fisher(model, [batch] * 10 + [None], text, "cpu")
        torch.testing.assert_close(once, many)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaisesRegex(RuntimeError, "zero parameters"):
            fisher_mask(model, [batch], [batch], text, 0.3, "cpu")

    def test_native_update_against_reference(self):
        import torch
        from torch import nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        from data.dataloader import PairedBatches
        from method.ovdu.tms import train_tms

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
        samples = [
            {"img": torch.randn(4), "label": i % 3, "domain": i // 5, "forget": i < 15}
            for i in range(20)
        ]
        rng = torch.Generator().manual_seed(cfg.seed)
        loader = DataLoader(samples, batch_sampler=PairedBatches(15, 5, 4, rng), generator=rng)

        # Independent reference, using the initial shuffle and explicit class pairs.
        batches = list(loader)
        rng.manual_seed(cfg.seed)
        text = torch.eye(3)
        params = list(reference.parameters())

        def fisher(forget, count):
            per_batch = []
            for batch in batches[:count]:
                side = (batch["domain"] < 3) == forget
                logits = F.normalize(reference.encode_image(batch["img"][side]), dim=-1)
                loss = F.cross_entropy(logits, batch["label"][side])
                per_batch.append(torch.autograd.grad(loss, params))
            return [torch.stack(g).square().mean(0) for g in zip(*per_batch)]

        masks = [
            (f - r) / (f + r + 1e-8) > cfg.fisher_threshold
            for f, r in zip(fisher(True, 4), fisher(False, 2))
        ]
        optimizer = torch.optim.AdamW(
            [p for p, m in zip(params, masks) if m.any()], lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        losses = []
        for batch in batches:
            forget = batch["domain"] < 3
            yr, yf = batch["label"][~forget], batch["label"][forget]
            hidden = reference.visual.ln_post(reference.visual.input(batch["img"]))
            logits = F.normalize(reference.visual.proj(hidden), dim=-1)
            ce = 0.25 * F.cross_entropy(logits[~forget], yr)
            ce -= 0.75 * F.cross_entropy(logits[forget], yf)
            zr, zf = F.normalize(hidden[~forget]), F.normalize(hidden[forget])
            pairs, neighbours = [], []
            for i, anchor in enumerate(zr):
                group = yr == yr[i]
                group[i] = False
                centroid = F.normalize(zr[group].sum(0), dim=0)
                for target in zf[yf == yr[i]]:
                    pairs.append(F.softplus(0.1 * (anchor @ target - anchor @ centroid)))
            for label, target in zip(yf, zf):
                others = zr[yr != label]
                if len(others):
                    neighbours.append(F.softplus(0.1 * (cfg.m_confuse - (others @ target).max())))
            tms = sum(torch.stack(values).mean() for values in (pairs, neighbours) if values)
            loss = ce + cfg.lambda_pref * tms
            reference.zero_grad(set_to_none=True)
            loss.backward()
            for p, mask in zip(params, masks):
                p.grad[~mask] = 0
            optimizer.step()
            losses.append(loss.item())

        history, ar, af = train_tms(model, loader, text, cfg, "cpu")
        self.assertEqual((ar, af), (0.25, 0.75))
        self.assertEqual(history[0]["steps"], 4)
        self.assertAlmostEqual(history[0]["L_total"], np.mean(losses), places=6)
        for name, param in model.state_dict().items():
            torch.testing.assert_close(param, reference.state_dict()[name], rtol=1e-6, atol=1e-7)
