"""Run LUR training and evaluation with the shared Office-Home engine."""

import torch

from method.engine import predict, train_epochs

from .loss import lur_loss
from .model import load_clip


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


def run(args, data, state, runs):
    from method.ovdu.OVDU.evaluation import _config_metrics

    cfg = data.cfg
    model = load_clip(args.weights, data.classnames, args.device)
    baseline = predict(model, data, args.device, model)
    initial = None
    if state is None and len(cfg.gamma) > 1:
        initial = {k: v.to("cpu", copy=True) for k, v in model.visual.state_dict().items()}
    legacy = state is not None and state.keys() == {"proj", "text", "scale"}
    if legacy:
        # Old projection-only checkpoints used the untouched pretrained ViT backbone.
        state = {
            **model.state_dict(),
            "visual.proj": state["proj"],
            "text": state["text"],
            "scale": state["scale"],
        }
    for gamma, _, loader, metrics in runs:
        if state is None:
            if initial is not None:
                model.visual.load_state_dict(initial)
            metrics["history"] = train_lur(model, loader, cfg, args.device)
            model.zero_grad(set_to_none=True)
        else:
            model.load_state_dict(state)
        pred = predict(model, data, args.device, model)
        metrics["editable"] = "visual.proj" if legacy else "visual"
        metrics.update(
            _config_metrics(
                pred, baseline, cfg.forget, data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
