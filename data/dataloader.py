"""Shared domain unlearning splits, few-shot support and paired PyTorch loaders."""

import random
import warnings
from collections import Counter, defaultdict
from itertools import cycle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, SubsetRandomSampler


def split_rows(rows, seed, test_fraction, *, duplicates=None, previous_test=None):
    """Keep exact image duplicates together, even across domains and classes."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    rng = random.Random(seed)
    cells = defaultdict(set)
    counts = Counter()
    duplicates = duplicates or {}
    for r in rows:
        image = duplicates.get(r["name"], r["name"])
        cells[r["d"], r["y"]].add(image)
        counts[image] += 1
    # Reserve exact duplicates for training to avoid crossing the split boundary.
    test = set()
    for cell, values in sorted(cells.items()):
        candidates = sorted(name for name in values if counts[name] == 1)
        n = max(1, round(len(values) * test_fraction))
        n = min(n, len(candidates), len(values) - 1)
        if n < 1:
            raise ValueError(f"Insufficient unique samples for {cell}")
        if previous_test is None:
            test.update(rng.sample(candidates, n))
        else:
            selected = previous_test.intersection(candidates)
            if len(selected) != n:
                raise ValueError(f"Existing split differs for {cell}. Use a new --out.")
            test.update(selected)
    for r in rows:
        r["test"] = r["name"] in test
    return rows


def sample_support(train, shots, seed):
    """Sample once in fixed domain order, independent of the forget set and gamma."""
    rng = random.Random(seed)
    support = {}
    for domain, samples in train.items():
        groups = defaultdict(list)
        for path, label in samples:
            groups[label].append((path, label))
        support[domain] = []
        for group in groups.values():
            rng.shuffle(group)
            support[domain].extend(group[:shots])
    return support


class DomainImages(Dataset):
    """Carry domain IDs explicitly so adapters can use any image directory layout."""

    def __init__(self, samples, transform, forget_ids=None):
        self.samples = samples
        self.transform = transform
        self.forget_ids = forget_ids

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, domain = self.samples[index]
        with Image.open(path) as source:
            image = self.transform(source.convert("RGB"))
        item = {"img": image, "label": label, "domain": domain}
        if self.forget_ids is not None:
            item["forget"] = domain in self.forget_ids
        return item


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


class DomainUnlearningDataLoader:
    """Build a shared train/test protocol from domain-indexed image samples."""

    def __init__(self, dataset, cfg, test):
        from open_clip import image_transform

        from data.common import forget_domains

        self.domains = tuple(dataset.domains)
        if len(self.domains) != len(set(self.domains)):
            raise ValueError("Each domain must have a unique name")
        if set(dataset.train) != set(self.domains) or set(dataset.val) != set(self.domains):
            raise ValueError("Both splits must contain the declared domains")
        forget = forget_domains(cfg.forget, self.domains)
        self.forget_ids = {self.domains.index(d) for d in forget}
        self.others = [d for d in self.domains if d not in forget]
        self.classnames = dataset.classnames
        self.val = dataset.val
        self.cfg = cfg
        self.split_seed = getattr(dataset, "split_seed", None)
        if self.split_seed is not None and self.split_seed != cfg.seed:
            warnings.warn(
                f"Using existing data split (seed {self.split_seed}) with run seed {cfg.seed}. "
                "Prepare a new split to change the split seed."
            )
        train = {d: dataset.train[d] for d in self.domains}
        self.support = sample_support(train, cfg.shots, cfg.seed)
        self.class_order = list(range(len(self.classnames)))
        # Only checkpoints from before the global seed setting have class_seed.
        random.Random(getattr(cfg, "class_seed", cfg.seed)).shuffle(self.class_order)
        self.transform = image_transform(224, is_train=False)
        rows = [
            (path, label, index)
            for index, domain in enumerate(self.domains)
            for path, label in self.val[domain]
        ]
        self.test_loader = DataLoader(
            DomainImages(rows, self.transform),
            batch_size=test.batch_size,
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=test.num_workers,
            pin_memory=True,
        )

    def split(self, gamma):
        """Select the seen classes and both support sets without building a training loader."""
        n_seen = max(1, round(len(self.class_order) * gamma))
        seen = set(self.class_order[:n_seen])
        forget, retain = [], []
        for index, domain in enumerate(self.domains):
            side = forget if index in self.forget_ids else retain
            side.extend(
                (path, label, index) for path, label in self.support[domain] if label in seen
            )
        if not forget or not retain:
            raise ValueError(
                "Both forget and retain sets must contain samples for the seen classes"
            )
        return (
            forget,
            retain,
            {
                "seen": sorted(seen),
                "heldout": sorted(self.class_order[n_seen:]),
                "split_seed": self.split_seed,
                "n_forget": len(forget),
                "n_retain": len(retain),
            },
        )

    def training(self, gamma):
        cfg = self.cfg
        forget, retain, metadata = self.split(gamma)
        rng = torch.Generator().manual_seed(cfg.seed)
        loader = DataLoader(
            DomainImages(forget + retain, self.transform, self.forget_ids),
            batch_sampler=PairedBatches(len(forget), len(retain), cfg.batch_size, rng),
            generator=rng,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        return loader, metadata

    def predictions(self, preds, labels):
        """The sequential test loader visits all classes in domain order."""
        outputs = {}
        start = 0
        for domain in self.domains:
            end = start + len(self.val[domain])
            outputs[domain] = {
                "preds": np.asarray(preds[start:end]),
                "labels": np.asarray(labels[start:end]),
            }
            start = end
        return outputs
