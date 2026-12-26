"""The same Office-Home training and evaluation batches for ADU and OVDU."""

from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from open_clip import image_transform
from torch.utils.data import BatchSampler, DataLoader, SubsetRandomSampler

from method.ovdu.OVDU.dataloaders import officehome
from method.ovdu.OVDU.dataloaders.data_loading import ImagePathDataset, build_support
from officehome import DOMAINS


class DomainImages(ImagePathDataset):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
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
        self.train, self.val, self.classnames, _ = officehome.load(
            SimpleNamespace(data_root=self.root)
        )
        self.cfg = cfg
        self.others = [d for d in DOMAINS if d != cfg.forget]
        self.transform = image_transform(224, is_train=False)
        rows = [row for d in DOMAINS for row in self.val[d]]
        self.test_loader = DataLoader(
            DomainImages(self.root, rows, self.transform),
            batch_size=test.batch_size,
            num_workers=test.num_workers,
            pin_memory=True,
        )

    def training(self, gamma):
        cfg = self.cfg
        forget, retain, seen, heldout = build_support(
            self.train, cfg.forget, self.others, cfg.shots, gamma, cfg.class_seed
        )
        rng = torch.Generator().manual_seed(cfg.class_seed)
        loader = DataLoader(
            DomainImages(self.root, forget + retain, self.transform),
            batch_sampler=PairedBatches(len(forget), len(retain), cfg.batch_size, rng),
            generator=rng,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        return loader, {
            "seen": seen,
            "heldout": heldout,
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
