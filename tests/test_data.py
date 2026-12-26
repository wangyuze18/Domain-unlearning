"""Check support selection with the upstream Office-Home loader, without weights or CUDA."""

import unittest
from importlib.util import find_spec
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory

from officehome import DOMAINS
from train import parse


@unittest.skipUnless(
    find_spec("torchvision")
    and find_spec("open_clip")
    and (Path(__file__).resolve().parents[1] / "method/ovdu/OVDU").is_dir(),
    "requires OpenCLIP, torchvision and the upstream OVDU checkout",
)
class DataTests(unittest.TestCase):
    def test_shared_support_and_full_test_vocabulary(self):
        import torch
        from PIL import Image

        from method.data import OfficeHome
        from method.official_ovdu import tms_views

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d, domain in enumerate(DOMAINS):
                for label in range(8):
                    image = Image.new("RGB", (4, 4), (d * 60, label * 30, 0))
                    for split in ("train", "val"):
                        folder = root / "office_home_dg" / domain / split / f"class_{label}"
                        folder.mkdir(parents=True)
                        image.save(folder / "0.jpg")
                        if split == "train":
                            image.save(folder / "1.jpg")

            def load(method):
                _, cfg, test = parse(["--method", method, "--shots", "1"])
                cfg.num_workers = test.num_workers = 0
                cfg.batch_size = 3  # exercise short final batches and repeat the forget side
                return OfficeHome(root, cfg, test)

            adu, ovdu = load("adu"), load("ovdu")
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
                self.assertEqual({label for _, label in mixed.dataset.samples}, seen)
                forget, retain = tms_views(paired, "art")
                # Fisher reads each side separately. TMS then reads both in lockstep.
                self.assertEqual(sum(len(y) for _, y in forget), len(seen))
                self.assertEqual(sum(len(y) for _, y in retain), 3 * len(seen))
                self.assertEqual(len(mixed), len(retain))
                for _ in range(2):
                    for batch, (xr, yr), (xf, yf) in zip(mixed, retain, cycle(forget)):
                        self.assertTrue(torch.equal(batch["img"], torch.cat((xf, xr))))
                        self.assertTrue(torch.equal(batch["label"], torch.cat((yf, yr))))
                        self.assertTrue((batch["domain"][: len(yf)] == 0).all())
                        self.assertTrue((batch["domain"][len(yf) :] != 0).all())
