"""LUR differentiable inner step and outer update."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from method.engine import train_epochs


def _domain_ce(logits, labels, domains):
    """Average samples within domains, then give each domain in this batch equal weight."""
    if not len(labels):
        raise ValueError("LUR needs both forget and retain samples in each batch")
    values = F.cross_entropy(logits, labels, reduction="none")
    _, ids, counts = torch.unique(domains, return_inverse=True, return_counts=True)
    return (values / counts[ids]).sum() / counts.numel()


def lur_loss(model, inputs, labels, domains, forget, *, alpha, lambda_f=1.0, first_order=False):
    """Compute CE_r(theta) - lambda_f * CE_f(theta - alpha * grad CE_r(theta)).

    Both logged CE terms are positive. Only the outer optimizer updates the model.
    """
    retain = ~forget
    # Only the retain pass needs a second derivative through ViT attention.
    # Fused SDPA kernels may not implement double backward.
    attention = sdpa_kernel(SDPBackend.MATH) if alpha and not first_order else nullcontext()
    with attention:
        loss_r = _domain_ce(model(inputs[retain]), labels[retain], domains[retain])
    if alpha:
        params = dict(model.visual.named_parameters(prefix="visual"))
        # Reuse loss_r in the outer objective even when taking the first-order shortcut.
        grads = torch.autograd.grad(
            loss_r, tuple(params.values()), create_graph=not first_order, retain_graph=True
        )
        fast = {name: torch.add(p, g, alpha=-alpha) for (name, p), g in zip(params.items(), grads)}
        del grads
        logits_f = functional_call(model, fast, (inputs[forget],))
    else:
        logits_f = model(inputs[forget])  # NegGrad+
    loss_f = _domain_ce(logits_f, labels[forget], domains[forget])
    return {"L_retain": loss_r, "L_forget": loss_f, "L_total": loss_r - lambda_f * loss_f}


def train_lur(model, loader, cfg, device):
    optimizer = torch.optim.SGD(model.visual.parameters(), lr=cfg.lr, momentum=cfg.momentum)

    def objective(inputs, labels, domains, forget):
        return lur_loss(
            model,
            inputs,
            labels,
            domains,
            forget,
            alpha=cfg.alpha,
            lambda_f=cfg.lambda_f,
            first_order=cfg.first_order,
        )

    return train_epochs(model, loader, cfg, device, optimizer, objective)
