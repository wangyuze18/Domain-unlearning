"""Shared Office-Home training and evaluation batches."""

import json
import random
import warnings
from collections import defaultdict
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from open_clip import image_transform
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, SubsetRandomSampler
from torchvision.datasets import ImageFolder

from officehome import DOMAINS


def load_splits(root):
    """Use the same sorted class IDs for every domain and both splits."""
    train, val = {}, {}
    classes = None
    for domain in DOMAINS:
        for split, dest in (("train", train), ("val", val)):
            folder = ImageFolder(root / domain / split)
            if classes is None:
                classes = folder.classes
            elif folder.classes != classes:
                raise ValueError(f"Class folders in {domain}/{split} differ from art/train.")
            dest[domain] = folder.samples
    return train, val, [name.replace("_", " ") for name in classes]


def sample_support(train, shots, seed):
    """Sample once in fixed domain order, independent of the forget set and gamma."""
    rng = random.Random(seed)
    support = {}
    for domain in DOMAINS:
        groups = defaultdict(list)
        for path, label in train[domain]:
            groups[label].append((path, label))
        support[domain] = []
        for group in groups.values():
            rng.shuffle(group)
            support[domain].extend(group[:shots])
    return support


class DomainImages(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = self.transform(source.convert("RGB"))
        domain = Path(path).parents[2].name  # domain/split/class/image
        return {"img": image, "label": label, "domain": DOMAINS.index(domain)}


class PairedBatches:
    """One batch of forget and retain indices per step, cycling the shorter side."""

    def __init__(self, n_forget, n_retain, size, rng):
        self.forget = BatchSampler(SubsetRandomSampler(range(n_forget), rng), size, False)
        retain = range(n_forget, n_forget + n_retain)
        self.retain = BatchSampler(SubsetRandomSampler(retain, rng), size, False)

    def __len__(self):
        return max(len(self.forget), len(self.retain))

    def __iter__(self):
        f, r = self.forget, self.retain
        pairs = zip(cycle(f), r) if len(f) <= len(r) else zip(f, cycle(r))
        for forget, retain in pairs:
            yield forget + retain


class OfficeHome:
    def __init__(self, root, cfg, test):
        self.root = (root / "office_home_dg").resolve()
        manifest = root / "manifest.json"
        self.split_seed = None
        if manifest.is_file():
            self.split_seed = json.loads(manifest.read_text(encoding="utf-8")).get("seed")
            if self.split_seed is not None and self.split_seed != cfg.seed:
                warnings.warn(
                    f"Using existing data split (seed {self.split_seed}) with run seed {cfg.seed}. "
                    "To change the split, run officehome.py with --seed and a new --out."
                )
        train, self.val, self.classnames = load_splits(self.root)
        self.cfg = cfg
        self.others = [d for d in DOMAINS if d not in cfg.forget]
        self.support = sample_support(train, cfg.shots, cfg.seed)
        self.class_order = list(range(len(self.classnames)))
        # Only checkpoints from before the global seed setting have class_seed.
        random.Random(getattr(cfg, "class_seed", cfg.seed)).shuffle(self.class_order)
        self.transform = image_transform(224, is_train=False)
        rows = [row for d in DOMAINS for row in self.val[d]]
        self.test_loader = DataLoader(
            DomainImages(rows, self.transform),
            batch_size=test.batch_size,
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=test.num_workers,
            pin_memory=True,
        )

    def training(self, gamma):
        cfg = self.cfg
        n_seen = max(1, round(len(self.class_order) * gamma))
        seen = set(self.class_order[:n_seen])
        forget, retain = [], []
        for domain, samples in self.support.items():
            side = forget if domain in cfg.forget else retain
            side.extend(sample for sample in samples if sample[1] in seen)
        rng = torch.Generator().manual_seed(cfg.seed)
        loader = DataLoader(
            DomainImages(forget + retain, self.transform),
            batch_sampler=PairedBatches(len(forget), len(retain), cfg.batch_size, rng),
            generator=rng,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        return loader, {
            "seen": sorted(seen),
            "heldout": sorted(self.class_order[n_seen:]),
            "split_seed": self.split_seed,
            "n_forget": len(forget),
            "n_retain": len(retain),
        }

    def predictions(self, preds, labels):
        """The sequential test loader visits all classes in domain order."""
        outputs = {}
        start = 0
        for domain in DOMAINS:
            end = start + len(self.val[domain])
            outputs[domain] = {
                "preds": np.asarray(preds[start:end]),
                "labels": np.asarray(labels[start:end]),
            }
            start = end
        return outputs
