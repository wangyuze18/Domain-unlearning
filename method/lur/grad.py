"""Compute the LUR gradient in chunks without changing the logical batch."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel


def _chunks(images, labels, domains, chunk):
    # A domain may span several chunks. Count it over the entire side of the batch.
    if not len(labels):
        raise ValueError("LUR needs both forget and retain samples in each batch")
    unique, ids, counts = torch.unique(domains, return_inverse=True, return_counts=True)
    denominators = counts[ids].float() * len(unique)
    return zip(images.split(chunk), labels.split(chunk), denominators.split(chunk))


def _summed_grad(model, named, side, chunk, *, retain):
    losses = []
    grads = None
    params = tuple(named.values())
    with sdpa_kernel(SDPBackend.MATH) if retain else nullcontext():
        for images, labels, weights in _chunks(*side, chunk):
            logits = model(images) if retain else functional_call(model, named, (images,))
            loss = (F.cross_entropy(logits, labels, reduction="none") / weights).sum()
            losses.append(loss.detach())
            part = torch.autograd.grad(loss, params)
            if grads is None:
                grads = list(part)
            else:
                torch._foreach_add_(grads, part)
            del logits, loss, part
    return torch.stack(losses).sum(), grads


def full_gradient(
    model, images, labels, domains, forget, alpha, lambda_f, chunk, *, first_order=False
):
    """Return detached [R, F, R - lambda_f * F] and gradients in visual parameter order."""
    named = dict(model.visual.named_parameters(prefix="visual"))
    params = tuple(named.values())
    retain = images[~forget], labels[~forget], domains[~forget]
    erase = images[forget], labels[forget], domains[forget]
    loss_r, grad_r = _summed_grad(model, named, retain, chunk, retain=True)

    # Treat the virtual weights as leaves. The Hessian term below accounts for
    # their dependence on the original weights without retaining all activations.
    with torch.no_grad():
        fast = {
            key: torch.add(param, grad, alpha=-alpha).requires_grad_(True)
            for (key, param), grad in zip(named.items(), grad_r)
        }
    loss_f, vector = _summed_grad(model, fast, erase, chunk, retain=False)
    del fast
    losses = torch.stack([loss_r, loss_f, loss_r - lambda_f * loss_f])
    if first_order or not alpha:
        torch._foreach_add_(grad_r, vector, alpha=-lambda_f)
        return losses, grad_r

    # With v = grad F(theta'), the outer gradient is grad R - lambda_f v
    # + alpha lambda_f H_R v. Recompute grad R and its Hessian product together.
    del grad_r
    with torch.no_grad():
        grads = list(torch._foreach_mul(vector, -lambda_f))
        torch._foreach_mul_(vector, alpha * lambda_f)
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
