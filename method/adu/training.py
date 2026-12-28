"""ADU domain loss, entropy objective and SGD schedule."""

from itertools import combinations

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, SequentialLR

from method.engine import train_epochs


def pairwise_mmd(features, domains):
    """Average biased Gaussian MMD over domain pairs with at least two samples each."""

    def kernel(x, y, sigma):
        xx = x.square().sum(1, keepdim=True)
        yy = y.square().sum(1, keepdim=True).T
        distance = xx + yy - 2 * (x @ y.T)
        return torch.exp(-distance / (2 * sigma.square()))

    total = features.new_zeros(())
    count = 0
    for a, b in combinations(domains.unique(), 2):
        # Index each pair separately to preserve the accumulation order in backward.
        x, y = features[domains == a], features[domains == b]
        if len(x) < 2 or len(y) < 2:
            continue
        with torch.no_grad():
            sigma = torch.cdist(x, y).median()
        xx = kernel(x, x, sigma)
        yy = kernel(y, y, sigma)
        xy = kernel(x, y, sigma)
        total += xx.mean() + yy.mean() - 2 * xy.mean()
        count += 1
    return total / count if count else total


def optimizer_and_scheduler(model, cfg):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
    )
    warmup = ConstantLR(optimizer, factor=cfg.warmup_lr / cfg.lr, total_iters=cfg.warmup_epochs)
    # Restart the cosine clock after warmup, retaining the full 50-epoch period.
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    return optimizer, scheduler


def train_adu(model, loader, cfg, device):
    optimizer, scheduler = optimizer_and_scheduler(model, cfg)

    def objective(images, labels, domains, forget):
        logits, domain_logits = model(images)
        retain_ce = F.cross_entropy(logits[~forget], labels[~forget])
        prob = logits[forget].softmax(dim=1)
        forget_entropy = -(prob * (prob + 1e-5).log()).sum(dim=1).mean()
        # ADU uses the raw domain ID as target and computes MMD on FP32 domain logits.
        mmd = pairwise_mmd(domain_logits.float(), domains) * cfg.mmd_weight
        ddl = F.cross_entropy(domain_logits, domains) * cfg.domainloss_weight
        domain_loss = ddl - mmd
        loss = retain_ce - forget_entropy
        loss += domain_loss  # Preserve the original FP16 accumulation.
        return {
            "L_retain": retain_ce,
            "L_forget": forget_entropy,
            "L_domain": domain_loss,
            "L_total": loss,
        }

    return train_epochs(model, loader, cfg, device, optimizer, objective, scheduler=scheduler)
