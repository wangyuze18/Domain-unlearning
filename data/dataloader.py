"""Shared domain unlearning data, full or few-shot data and paired PyTorch loaders."""

import random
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
        # 以较长侧定义每轮步数。短侧只循环已抽出的批次，不在轮内重新打乱。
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
        # 先在所有域固定支持集，再按 γ 截取同一类别排列的前缀。
        # 这样改变遗忘域或类别比例时，同一域同一类中抽到的图片保持不变。
        train = {d: dataset.train[d] for d in self.domains}
        self.support = sample_support(train, cfg.shots, cfg.seed)
        self.class_order = list(range(len(self.classnames)))
        random.Random(cfg.seed).shuffle(self.class_order)
        self.transform = image_transform(224, is_train=False)
        # 评测始终遍历全图，每张图一次。shots 和 γ 只改变训练清单。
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
        # 训练与评测使用独立的随机数生成器，评测次数不会改变训练顺序。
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
