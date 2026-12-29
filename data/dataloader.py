"""Shared domain unlearning data, full or few-shot data and paired PyTorch loaders."""

import random
import warnings
from collections import defaultdict
from itertools import cycle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, SubsetRandomSampler


def sample_support(train, shots, seed):
    """Keep all training images or sample once per domain and class."""
    if shots == "all":
        return train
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
    """Keep a fixed, complete evaluation set independent of few-shot training support."""

    def __init__(self, dataset, cfg, test):
        from open_clip import image_transform

        from data.common import forget_domains

        self.domains = tuple(dataset.domains)
        if len(self.domains) != len(set(self.domains)):
            raise ValueError("Each domain must have a unique name")
        if set(dataset.train) != set(self.domains):
            raise ValueError("Training samples must cover the declared domains")
        forget = forget_domains(cfg.forget, self.domains)
        self.forget_ids = {self.domains.index(d) for d in forget}
        self.others = [d for d in self.domains if d not in forget]
        self.classnames = dataset.classnames
        self.cfg = cfg
        self.split_seed = getattr(dataset, "split_seed", None)
        if self.split_seed is not None and self.split_seed != cfg.seed:
            warnings.warn(
                f"Using existing data split (seed {self.split_seed}) with run seed {cfg.seed}. "
                "This is the original split of a legacy checkpoint."
            )
        train = {d: dataset.train[d] for d in self.domains}
        self.support = sample_support(train, cfg.shots, cfg.seed)
        self.class_order = list(range(len(self.classnames)))
        # Only checkpoints from before the global seed setting have class_seed.
        random.Random(getattr(cfg, "class_seed", cfg.seed)).shuffle(self.class_order)
        self.transform = image_transform(224, is_train=False)
        # The adapters merge all source splits. Never filter this list by shots or gamma.
        self.eval_counts = {d: len(samples) for d, samples in train.items()}
        evaluation = [
            (path, label, i) for i, d in enumerate(self.domains) for path, label in train[d]
        ]
        self.test_loader = DataLoader(
            DomainImages(evaluation, self.transform),
            batch_size=test.batch_size,
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=test.num_workers,
            pin_memory=True,
        )

    def split(self, gamma):
        """Restrict the training examples to the selected classes, then group by domain."""
        n_seen = max(1, round(len(self.class_order) * gamma))
        seen = set(self.class_order[:n_seen])
        forget, retain = [], []
        for index, domain in enumerate(self.domains):
            selected = [
                (path, label, index) for path, label in self.support[domain] if label in seen
            ]
            if not selected:
                raise ValueError(f"No training samples for {domain} among the selected classes")
            side = forget if index in self.forget_ids else retain
            side.extend(selected)
        return (
            forget,
            retain,
            {
                "seen": sorted(seen),
                "heldout": sorted(self.class_order[n_seen:]),
                "split_seed": self.split_seed,
                "evaluation_set": "all",
                "n_evaluation": len(self.test_loader.dataset),
                "evaluation_counts": self.eval_counts,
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
        """Slice the exact domain-ordered evaluation pass and reject incomplete output."""
        rows = self.test_loader.dataset.samples
        if len(preds) != len(rows) or len(labels) != len(rows):
            raise ValueError("Prediction count does not match the evaluation set")
        if any(y != target for (_, target, _), y in zip(rows, labels)):
            raise ValueError("Labels do not match the evaluation sample order")
        outputs = {}
        start = 0
        for domain in self.domains:
            end = start + self.eval_counts[domain]
            outputs[domain] = {
                "preds": np.asarray(preds[start:end]),
                "labels": np.asarray(labels[start:end]),
            }
            start = end
        return outputs
