"""Compute the OVDU Fisher mask and recover the original first-epoch batch order."""

from contextlib import contextmanager
from itertools import islice, tee

import torch
import torch.nn.functional as F

from method.ovdu import BASE_MODEL, LARGE_MODEL


def compute_fisher(model, batches, text, device):
    """每侧最多取 10 个原始批次，逐参数累加 CE 梯度的平方，最后按批次数平均。"""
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
        # 只放行对遗忘侧相对更敏感的梯度。阈值比较的是相对差异，不是参数比例。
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
    """Fisher 估计不计短侧循环的重复批次，退出时恢复训练首轮的打乱顺序。"""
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

    def side(stream, flag, size):
        # 两侧轮流消费同一数据流。取出后即释放该侧图片，避免缓存整批图像。
        for pair in islice(stream, size):
            yield pair.pop(flag)

    batches = split_batches()
    first, second = tee(batches)
    try:
        yield side(first, True, len(sampler.forget)), side(second, False, len(sampler.retain))
    finally:
        batches.close()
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

    # Mini-DomainNet 各档的阈值可能不同。多档运行必须传入当前档的 γ。
    if gamma is None:
        if len(train.gamma) != 1:
            raise ValueError("Pass the current gamma when sweeping class fractions")
        gamma = train.gamma[0]
    if gamma == 0.25:
        return 0.3
    if getattr(train, "model", BASE_MODEL) == LARGE_MODEL:
        return 0.15 if domain == "real" else 0.3
    return 0.3 if domain == "real" else 0.5
