"""LUR 每个配对批次计算一次完整二阶梯度，只更新原始视觉编码器。"""

import torch

from method.lur.grad import full_gradient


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
            losses, grads = full_gradient(model, *items, cfg.alpha, cfg.lambda_f, cfg.chunk)
            if not torch.isfinite(losses).all():
                raise FloatingPointError(f"Non-finite LUR loss at epoch {epoch}, step {step}")
            for param, grad in zip(params, grads, strict=True):
                param.grad = grad
            del grads, grad
            # 无穷大阈值只用来记录梯度范数并拦截 NaN/Inf，不裁剪有限梯度。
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
