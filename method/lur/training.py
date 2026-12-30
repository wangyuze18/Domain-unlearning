"""LUR objective and chunked AdamW training of the CLIP visual encoder."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from method.lur.grad import full_gradient


def _domain_ce(logits, labels, domains):
    """Average samples within domains, then give each domain in this batch equal weight."""
    if not len(labels):
        raise ValueError("LUR needs both forget and retain samples in each batch")
    values = F.cross_entropy(logits, labels, reduction="none")
    _, ids, counts = torch.unique(domains, return_inverse=True, return_counts=True)
    return (values / counts[ids]).sum() / counts.numel()


def lur_loss(model, inputs, labels, domains, forget, *, alpha, lambda_f=1.0, first_order=False):
    """Unchunked objective CE_r(theta) - lambda_f * CE_f(theta - alpha * grad CE_r(theta)).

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
    """Apply one AdamW update per paired batch, regardless of the number of chunks."""
    params = list(model.visual.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=tuple(map(float, cfg.betas)),
        eps=cfg.eps,
    )
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = torch.zeros(3, device=device)
        norms = []
        for step, batch in enumerate(loader, 1):
            items = tuple(
                batch[key].to(device, non_blocking=True)
                for key in ("img", "label", "domain", "forget")
            )
            optimizer.zero_grad(set_to_none=True)
            losses, grads = full_gradient(
                model, *items, cfg.alpha, cfg.lambda_f, cfg.chunk, first_order=cfg.first_order
            )
            if not torch.isfinite(losses).all():
                raise FloatingPointError(f"Non-finite LUR loss at epoch {epoch}, step {step}")
            for param, grad in zip(params, grads, strict=True):
                param.grad = grad
            del grads, grad
            # Check and record the gradient norm without clipping finite gradients.
            norm = torch.nn.utils.clip_grad_norm_(params, float("inf"), error_if_nonfinite=True)
            norms.append(norm.item())
            optimizer.step()
            total.add_(losses)
        if not norms:
            raise ValueError("The training loader yielded no batches")
        optimizer.zero_grad(set_to_none=True)
        retain, forget, loss = (total / len(norms)).tolist()
        history.append(
            {
                "epoch": epoch,
                "steps": len(norms),
                "L_retain": retain,
                "L_forget": forget,
                "L_total": loss,
                "grad_norm_mean": sum(norms) / len(norms),
                "grad_norm_max": max(norms),
            }
        )
        print(f"Epoch {epoch:02d} | loss={loss:.4f}", flush=True)
    return history
