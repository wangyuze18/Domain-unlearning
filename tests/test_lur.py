"""Check the LUR update independently of CLIP weights, CUDA and Office-Home."""

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.nn.functional as F

from main import parse
from method.lur.grad import full_gradient
from method.lur.model import VisualLUR, load_clip
from method.lur.training import train_lur


class LURConfigTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        _, cfg, _ = parse(["--method", "lur"])
        self.assertFalse(hasattr(cfg, "first_order"))
        self.assertEqual((cfg.epochs, cfg.lr, cfg.alpha, cfg.lambda_f), (5, 1e-5, 1e-6, 1.0))
        self.assertEqual((cfg.optim, cfg.weight_decay, cfg.eps), ("adamw", 0.01, 1e-8))
        self.assertEqual(cfg.betas, [0.9, 0.999])
        self.assertEqual((cfg.logits, cfg.precision), ("cosine", "fp32"))
        self.assertEqual((cfg.seed, cfg.shots, cfg.batch_size, cfg.chunk), (42, 8, 64, 16))
        self.assertEqual(cfg.gamma, [0.25, 0.5, 0.75, 1.0])
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "train.yaml"
            config.write_text("alpha: 0.01\nlr: 0.02\nepochs: 2\n")
            _, cfg, _ = parse(
                [
                    "--method",
                    "lur",
                    "--config",
                    str(config),
                    "--alpha",
                    "0",
                    "--lambda-f",
                    "0.4",
                    "--forget",
                    "product",
                    "art",
                ]
            )
        self.assertEqual((cfg.alpha, cfg.lambda_f, cfg.lr, cfg.epochs), (0, 0.4, 0.02, 2))
        self.assertEqual(cfg.forget, ["art", "product"])

    def test_invalid_options(self):
        for args in (
            ["lur", "--alpha", "-1"],
            ["lur", "--lambda-f", "nan"],
            ["lur", "--shots", "0"],
            ["lur", "--first-order"],
            ["ovdu", "--alpha", "0.1"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(["--method", *args])

    def test_invalid_training_settings(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "train.yaml"
            for option in (
                "chunk: 0",
                "chunk: 2.5",
                "optim: sgd",
                "betas: [0.9, 1]",
                "betas: [0.9]",
                "eps: 0",
                "weight_decay: -0.1",
                "logits: scaled",
                "precision: fp16",
            ):
                config.write_text(option)
                with (
                    self.subTest(option=option),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse(["--method", "lur", "--config", str(config)])


class LURTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(11)

        def sample(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        visual = torch.nn.Sequential(
            torch.nn.Linear(4, 5), torch.nn.Tanh(), torch.nn.Linear(5, 3)
        ).double()
        with torch.no_grad():
            for param in visual.parameters():
                param.copy_(sample(*param.shape))
        self.model = VisualLUR(visual, F.normalize(sample(5, 3)))
        self.params = tuple(self.model.visual.parameters())
        self.direction = [sample(*p.shape) for p in self.params]
        self.x = sample(8, 4)
        self.y = torch.tensor([2, 0, 1, 2, 1, 0, 1, 2])
        self.domains = torch.tensor([0, 1, 0, 2, 2, 3, 3, 3])
        self.forget = (self.domains == 0) | (self.domains == 2)
        self.alpha, self.weight = 0.23, 0.7

    def reference_losses(self):
        # 独立整批参考实现，只用于验证分块二阶梯度。
        def domain_loss(logits, side):
            domains, labels = self.domains[side], self.y[side]
            return torch.stack(
                [
                    F.cross_entropy(logits[domains == d], labels[domains == d])
                    for d in domains.unique()
                ]
            ).mean()

        retain = domain_loss(self.model(self.x[~self.forget]), ~self.forget)
        grads = torch.autograd.grad(retain, self.params, create_graph=True)
        virtual = {
            k: p - self.alpha * g
            for (k, p), g in zip(self.model.named_parameters(), grads, strict=True)
        }
        logits = torch.func.functional_call(self.model, virtual, (self.x[self.forget],))
        forget_ce = domain_loss(logits, self.forget)
        # 用原始正交叉熵独立计算总损失，校验改写前后的更新等价。
        return torch.stack([retain, -forget_ce, retain - self.weight * forget_ce])

    def test_chunked_gradient_matches_full_objective(self):
        for alpha in (0.0, 1e-6, 1e-3, 0.23):
            self.alpha = alpha
            reference = self.reference_losses()
            expected = torch.autograd.grad(reference[-1], self.params)
            for chunk in (1, 3, 16):
                with self.subTest(alpha=alpha, chunk=chunk):
                    losses, grads = full_gradient(
                        self.model,
                        self.x,
                        self.y,
                        self.domains,
                        self.forget,
                        alpha,
                        self.weight,
                        chunk,
                    )
                    torch.testing.assert_close(losses, reference, atol=1e-12, rtol=1e-10)
                    for actual, target in zip(grads, expected, strict=True):
                        torch.testing.assert_close(actual, target, atol=1e-12, rtol=1e-10)

    def test_second_order_matches_finite_difference(self):
        start = [p.detach().clone() for p in self.params]
        _, full = full_gradient(
            self.model, self.x, self.y, self.domains, self.forget, self.alpha, self.weight, chunk=3
        )
        for p, original in zip(self.params, start):
            self.assertIsNone(p.grad)
            torch.testing.assert_close(p, original, rtol=0, atol=0)

        # Perturb the entire visual tower, recomputing its virtual update each time.
        h = 1e-5
        vals = []
        for sign in (1, -1):
            with torch.no_grad():
                for p, original, direction in zip(self.params, start, self.direction):
                    p.copy_(original + sign * h * direction)
            vals.append(self.reference_losses()[-1].detach())
        actual = sum((g * d).sum() for g, d in zip(full, self.direction))
        torch.testing.assert_close(actual, (vals[0] - vals[1]) / (2 * h), atol=1e-8, rtol=1e-6)

    def test_zero_step_is_domain_balanced_neggrad_plus(self):
        self.alpha = 0
        logits = self.model(self.x)
        ce = [
            F.cross_entropy(logits[self.domains == d], self.y[self.domains == d]) for d in range(4)
        ]
        expected = (ce[1] + ce[3]) / 2 - self.weight * (ce[0] + ce[2]) / 2
        actual = self.reference_losses()[-1]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, self.params),
            torch.autograd.grad(expected, self.params),
        )

    def test_one_outer_update_on_original_visual_encoder(self):
        _, cfg, _ = parse(["--method", "lur", "--forget", "art", "product"])
        cfg.alpha, cfg.lambda_f, cfg.epochs = self.alpha, self.weight, 1
        cfg.chunk = 3  # split a domain and leave a partial chunk on both sides
        grads = torch.autograd.grad(self.reference_losses()[-1], self.params)
        expected = [
            p.detach() * (1 - cfg.lr * cfg.weight_decay) - cfg.lr * g / (g.abs() + cfg.eps)
            for p, g in zip(self.params, grads)
        ]
        text = self.model.text.clone()
        batch = {"img": self.x, "label": self.y, "domain": self.domains, "forget": self.forget}
        history = train_lur(self.model, [batch], cfg, "cpu")
        self.assertEqual(history[0]["steps"], 1)
        self.assertLess(history[0]["L_forget"], 0)
        self.assertAlmostEqual(
            history[0]["L_total"],
            history[0]["L_retain"] + cfg.lambda_f * history[0]["L_forget"],
            places=6,
        )
        self.assertGreater(history[0]["grad_norm_mean"], 0)
        self.assertEqual(history[0]["grad_norm_mean"], history[0]["grad_norm_max"])
        for p, target in zip(self.params, expected):
            torch.testing.assert_close(p, target)
        torch.testing.assert_close(self.model.text, text)
        self.assertNotIn("scale", self.model.state_dict())

    def test_only_vit_changes_with_second_order_attention(self):
        import open_clip

        torch.manual_seed(8)
        clip = open_clip.CLIP(
            embed_dim=12,
            vision_cfg={
                "image_size": 16,
                "patch_size": 4,
                "width": 32,
                "head_width": 16,
                "layers": 2,
            },
            text_cfg={"context_length": 6, "vocab_size": 32, "width": 16, "heads": 2, "layers": 1},
            quick_gelu=True,
        )
        images = torch.randn(8, 3, 16, 16)
        tokens = torch.randint(0, 32, (3, 6))
        with (
            patch.object(open_clip, "load_openai_model", return_value=clip),
            patch.object(open_clip, "get_tokenizer", return_value=lambda names: tokens),
        ):
            model = load_clip(None, ["chair", "cat", "dog"], "cpu")
        with torch.no_grad():
            image = F.normalize(clip.encode_image(images), dim=-1)
            text = F.normalize(clip.encode_text(tokens), dim=-1)
            torch.testing.assert_close(model(images), image @ text.T)
            self.assertFalse(hasattr(model, "logit_scale"))
        before = {k: p.detach().clone() for k, p in clip.named_parameters()}
        _, cfg, _ = parse(["--method", "lur", "--forget", "art", "product"])
        cfg.epochs = 1
        batch = {"img": images, "label": self.y, "domain": self.domains, "forget": self.forget}
        train_lur(model, [batch], cfg, "cpu")
        for name, p in clip.named_parameters():
            with self.subTest(name=name):
                if name.startswith("visual."):
                    self.assertTrue(p.requires_grad)
                    self.assertIsNone(p.grad)  # gradients are released after each epoch
                    self.assertFalse(torch.equal(p, before[name]))
                else:
                    self.assertFalse(p.requires_grad)
                    self.assertIsNone(p.grad)
                    torch.testing.assert_close(p, before[name], rtol=0, atol=0)
