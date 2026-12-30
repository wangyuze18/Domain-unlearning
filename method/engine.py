"""Shared PyTorch optimization and evaluation for the paired domain batches."""

from collections import defaultdict

import torch

from method.evaluation import evaluate


def visual_runs(model, runs, cfg):
    """OVDU 和 LUR 只更新视觉塔。每档 γ 都从同一初始权重开始。"""
    initial = None
    if len(cfg.gamma) > 1:
        initial = {k: v.to("cpu", copy=True) for k, v in model.visual.state_dict().items()}
    for run in runs:
        if initial is not None:
            model.visual.load_state_dict(initial)
        yield run


def train_epochs(model, loader, cfg, device, optimizer, objective, *, scheduler=None, masks=()):
    """Each objective returns scalar loss terms with L_total as the backward target."""
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        totals = defaultdict(float)
        step = 0
        for step, batch in enumerate(loader, 1):
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            domains = batch["domain"].to(device)
            forget = batch["forget"].to(device)

            # Fisher 掩码可能排除整个张量，仍要清除它在上一批留下的梯度。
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
def predict(model, data, device, logits, metrics):
    """顺序遍历所有图片一次，按原域顺序拆回预测，再计算表格指标。"""
    model.eval()
    preds, labels = [], []
    for batch in data.test_loader:
        scores = logits(batch["img"].to(device))
        preds.extend(scores.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    predictions = data.predictions(preds, labels)
    evaluate(predictions, data.cfg.forget, metrics)
    scores = metrics["pooled"]
    print(" ".join(f"{key}={value:.2f}" for key, value in scores.items()), flush=True)
    return predictions
