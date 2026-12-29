"""OVDU training and evaluation entry point."""

from pathlib import Path

# This public module also owns the implementation in the same-named directory.
__path__ = [str(Path(__file__).with_suffix(""))]

BASE_MODEL = "ViT-B-16-quickgelu"
LARGE_MODEL = "ViT-L-14-quickgelu"


def run(args, data, state, runs):
    from method.engine import predict
    from method.evaluation import config_metrics
    from method.ovdu.fisher import fisher_threshold
    from method.ovdu.model import load_clip
    from method.ovdu.tms import train_tms

    cfg = data.cfg
    model, text, logits = load_clip(args.weights, data.classnames, args.device, cfg.model)
    if len(cfg.gamma) > 1:
        initial = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    baseline = None
    for gamma, _, loader, metrics in runs:
        if state is None and len(cfg.gamma) > 1:
            model.visual.load_state_dict(initial)
        # Full-image evaluation has identical zero-shot inputs for every fraction.
        # Scores for seen and unseen classes are still recomputed for each split.
        if baseline is None:
            baseline = predict(model, data, args.device, logits)
        # Use the very same value for mask construction and the per-fraction report.
        metrics["threshold"] = fisher_threshold(cfg, gamma)
        if state is None:
            history, ar, af = train_tms(
                model, loader, text, cfg, args.device, threshold=metrics["threshold"]
            )
            metrics.update(history=history, alpha_retain=ar, alpha_forget=af)
        else:
            model.load_state_dict(state)
        pred = predict(model, data, args.device, logits)
        metrics.update(
            config_metrics(
                pred, baseline, cfg.forget, data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
