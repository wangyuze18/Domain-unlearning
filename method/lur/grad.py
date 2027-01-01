"""分块计算 LUR 的完整二阶梯度，避免同时保留整批 ViT 的反向计算图。"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel


def _chunks(images, labels, domains, chunk):
    # 同一侧有 D 个域，域 d 有 n_d 张图。每张图权重为 1/(D*n_d)。
    # 先在整个逻辑批次统计，再切块，避免跨块的域或尾块被重复加权。
    if not len(labels):
        raise ValueError("LUR needs both forget and retain samples in each batch")
    unique, ids, counts = torch.unique(domains, return_inverse=True, return_counts=True)
    denominators = counts[ids].float() * len(unique)
    return zip(images.split(chunk), labels.split(chunk), denominators.split(chunk))


def _summed_grad(model, named, side, chunk, *, retain):
    losses = []
    grads = None
    params = tuple(named.values())
    # 保留侧在重算时需要二阶反传，前后都使用支持二阶求导的数学注意力内核。
    with sdpa_kernel(SDPBackend.MATH) if retain else nullcontext():
        for images, labels, weights in _chunks(*side, chunk):
            logits = model(images) if retain else functional_call(model, named, (images,))
            ce = (F.cross_entropy(logits, labels, reduction="none") / weights).sum()
            loss = ce if retain else -ce
            losses.append(loss.detach())
            part = torch.autograd.grad(loss, params)
            if grads is None:
                grads = list(part)
            else:
                torch._foreach_add_(grads, part)
            del logits, ce, loss, part
    return torch.stack(losses).sum(), grads


def full_gradient(model, images, labels, domains, forget, alpha, lambda_f, chunk):
    """L_r = CE_r，L_f = −CE_f。目标为 L_r(θ) + λ_f L_f(θ′)，θ′ = θ − α∇L_r(θ)。"""
    named = dict(model.visual.named_parameters(prefix="visual"))
    params = tuple(named.values())
    retain = images[~forget], labels[~forget], domains[~forget]
    erase = images[forget], labels[forget], domains[forget]
    loss_r, grad_r = _summed_grad(model, named, retain, chunk, retain=True)

    # 用保留梯度构造临时权重 θ′。把它当叶子求 v = ∇L_f(θ′)，原模型参数保持不变。
    with torch.no_grad():
        fast = {
            key: torch.add(param, grad, alpha=-alpha).requires_grad_(True)
            for (key, param), grad in zip(named.items(), grad_r)
        }
    loss_f, vector = _summed_grad(model, fast, erase, chunk, retain=False)
    del fast
    losses = torch.stack([loss_r, loss_f, loss_r + lambda_f * loss_f])

    # v 已包含负交叉熵的符号。链式法则给出 ∇L_r + λ_f v − αλ_f H_r v。
    # 先放入 λ_f v，再逐块用 (1, −αλ_f v) 求保留梯度与 Hessian 向量积之和。
    del grad_r
    with torch.no_grad():
        grads = list(torch._foreach_mul(vector, lambda_f))
        torch._foreach_mul_(vector, -alpha * lambda_f)
    with sdpa_kernel(SDPBackend.MATH):
        for x, y, weights in _chunks(*retain, chunk):
            loss = (F.cross_entropy(model(x), y, reduction="none") / weights).sum()
            first = torch.autograd.grad(loss, params, create_graph=True)
            part = torch.autograd.grad(
                (loss, *first), params, grad_outputs=(torch.ones_like(loss), *vector)
            )
            with torch.no_grad():
                torch._foreach_add_(grads, part)
            del first, part, loss
    return losses, grads
