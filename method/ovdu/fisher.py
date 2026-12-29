"""Compute the OVDU Fisher mask and recover the original first-epoch batch order."""

from contextlib import contextmanager
from itertools import islice, tee

import torch
import torch.nn.functional as F

from method.ovdu import BASE_MODEL, LARGE_MODEL


def compute_fisher(model, batches, text, device):
    """Average squared CE gradients over up to ten batches, accumulating on CPU."""
    model.eval()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    scores = {name: torch.zeros_like(p, device="cpu") for name, p in params.items()}
    count = 0
    for count, (images, labels) in enumerate(islice(batches, 10), 1):
        model.zero_grad(set_to_none=True)
        features = F.normalize(model.encode_image(images.to(device)), dim=-1)
        F.cross_entropy(features @ text.T, labels.to(device)).backward()
        for name, param in params.items():
            if param.grad is not None:
                scores[name].add_(param.grad.detach().square().cpu())
    model.zero_grad(set_to_none=True)
    if count:
        for score in scores.values():
            score.div_(count)
    return scores


def fisher_mask(model, forget, retain, text, threshold, device):
    forgotten = compute_fisher(model, forget, text, device)
    retained = compute_fisher(model, retain, text, device)
    masks = {}
    selected = total = 0
    for name, f in forgotten.items():
        r = retained[name]
        mask = (f - r) / (f + r + 1e-8) > threshold
        selected += mask.sum().item()
        total += mask.numel()
        masks[name] = mask.to(device)
    if not selected:
        raise RuntimeError("The Fisher mask selected zero parameters.")
    print(f"Fisher threshold {threshold:g}, selected {selected:,}/{total:,} parameters")
    return masks


@contextmanager
def fisher_views(loader):
    """Read the paired loader once without cycling either side for the Fisher pass."""
    sampler = loader.batch_sampler
    state = loader.generator.get_state()

    def split_batches():
        for step, batch in enumerate(loader):
            mask = batch["forget"]
            images, labels = batch["img"], batch["label"]
            pair = {}
            if step < len(sampler.forget):
                pair[True] = images[mask], labels[mask]
            if step < len(sampler.retain):
                pair[False] = images[~mask], labels[~mask]
            yield pair

    class Side:
        def __init__(self, stream, is_forget, size):
            self.stream = stream
            self.is_forget = is_forget
            self.size = size

        def __len__(self):
            return self.size

        def __iter__(self):
            for pair in islice(self.stream, self.size):
                yield pair.pop(self.is_forget)  # Release this side while tee buffers the other.

    batches = split_batches()
    first, second = tee(batches)
    try:
        yield Side(first, True, len(sampler.forget)), Side(second, False, len(sampler.retain))
    finally:
        batches.close()  # The Fisher estimate can stop after the first ten batches.
        # Epoch one must use exactly the same shuffle as ADU.
        loader.generator.set_state(state)


def fisher_threshold(train, gamma=None):
    """Resolve the author's single-domain default for the active class fraction."""
    if train.fisher_threshold is not None:
        return train.fisher_threshold
    if len(train.forget) != 1:
        return 0.3  # Project convention for one joint mask across multiple domains.
    domain = train.forget[0]
    dataset = getattr(train, "dataset", "officehome")
    if dataset == "pacs":
        return 0.15 if domain == "photo" else 0.3
    if dataset == "officehome":
        return 0.15 if domain == "real_world" else 0.3

    # Mini-DomainNet. A sweep must pass its current fraction, never the first one.
    if gamma is None:
        if len(train.gamma) != 1:
            raise ValueError("Pass the current gamma when sweeping class fractions")
        gamma = train.gamma[0]
    if gamma == 0.25:
        return 0.3
    if getattr(train, "model", BASE_MODEL) == LARGE_MODEL:
        return 0.15 if domain == "real" else 0.3
    return 0.3 if domain == "real" else 0.5
