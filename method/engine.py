"""Shared PyTorch optimization and evaluation for the paired Office-Home batches."""

from collections import defaultdict

import torch

from officehome import DOMAINS


def train_epochs(model, loader, cfg, device, optimizer, objective, *, scheduler=None, masks=()):
    """Each objective returns scalar loss terms with L_total as the backward target."""
    targets = torch.tensor([DOMAINS.index(d) for d in cfg.forget], device=device)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        totals = defaultdict(float)
        step = 0
        for step, batch in enumerate(loader, 1):
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            domains = batch["domain"].to(device)
            forget = torch.isin(domains, targets)

            # Some masked parameters are absent from the optimizer but still get gradients.
            model.zero_grad(set_to_none=True)
            terms = objective(images, labels, domains, forget)
            loss = terms["L_total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            for param, mask in masks:
                if param.grad is not None:
                    param.grad.mul_(mask)
            optimizer.step()

            for name, value in terms.items():
                totals[name] += value.item()

        if not step:
            raise ValueError("The training loader yielded no batches")
        if scheduler is not None:
            scheduler.step()
        averages = {name: total / step for name, total in totals.items()}
        history.append({"epoch": epoch, "steps": step, **averages})
        print(f"Epoch {epoch:02d} | loss={averages['L_total']:.4f}", flush=True)
    return history


@torch.no_grad()
def predict(model, data, device, logits):
    """Preserve the sequential test loader's domain and class order."""
    model.eval()
    preds, labels = [], []
    for batch in data.test_loader:
        scores = logits(batch["img"].to(device))
        preds.extend(scores.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return data.predictions(preds, labels)
