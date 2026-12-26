"""Check support selection with the upstream Office-Home loader, without weights or CUDA."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from officehome import DOMAINS
from train import parse


@unittest.skipUnless(
    find_spec("torchvision")
    and (Path(__file__).resolve().parents[1] / "method/ovdu/OVDU").is_dir(),
    "requires torchvision and the upstream OVDU checkout",
)
class DataTests(unittest.TestCase):
    def test_shared_support_and_full_test_vocabulary(self):
        from PIL import Image
        from torchvision.transforms import ToTensor

        from method.data import OfficeHome

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGB", (4, 4))
            for domain in DOMAINS:
                for label in range(8):
                    for split in ("train", "val"):
                        folder = root / "office_home_dg" / domain / split / f"class_{label}"
                        folder.mkdir(parents=True)
                        image.save(folder / "0.jpg")
                        if split == "train":
                            image.save(folder / "1.jpg")

            adu, ovdu = [
                OfficeHome(root, parse(["--method", method, "--shots", "1"])[1])
                for method in ("adu", "ovdu")
            ]
            previous = set()
            for gamma in adu.cfg.gamma:
                forget, retain, metrics = adu.support(gamma)
                self.assertEqual((forget, retain, metrics), ovdu.support(gamma))
                seen = set(metrics["seen"])
                self.assertTrue(previous < seen)
                previous = seen
                self.assertEqual(len(seen), int(8 * gamma))
                self.assertEqual(set(metrics["heldout"]), set(range(8)) - seen)
                self.assertEqual((len(forget), len(retain)), (len(seen), 3 * len(seen)))
                self.assertEqual({label for _, label in forget + retain}, seen)
                self.assertEqual({label for _, label in adu.val["art"]}, set(range(8)))
                batch = next(
                    iter(adu.loader(forget + retain, ToTensor(), 128, 0, with_domain=True))
                )
                self.assertEqual(set(batch["domain"].tolist()), set(range(4)))
                self.assertEqual(set(batch["label"].tolist()), seen)
