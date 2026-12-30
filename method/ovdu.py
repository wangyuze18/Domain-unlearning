"""OVDU training and evaluation entry point."""

from pathlib import Path

# This public module also owns the implementation in the same-named directory.
__path__ = [str(Path(__file__).with_suffix(""))]

BASE_MODEL = "ViT-B-16-quickgelu"
LARGE_MODEL = "ViT-L-14-quickgelu"


def run(args, data, state, runs):
    from method.engine import predict, visual_runs
    from method.ovdu.fisher import fisher_threshold
    from method.ovdu.model import load_clip
    from method.ovdu.tms import train_tms

    cfg = data.cfg
    model, text, logits = load_clip(args.weights, data.classnames, args.device, cfg.model)
    for gamma, _, loader, metrics in visual_runs(model, runs, cfg):
        # Mini-DomainNet 的默认阈值随 γ 变化。训练和结果记录共用同一个值。
        metrics["threshold"] = fisher_threshold(cfg, gamma)
        if state is None:
            history, ar, af = train_tms(
                model, loader, text, cfg, args.device, threshold=metrics["threshold"]
            )
            metrics.update(history=history, alpha_retain=ar, alpha_forget=af)
        else:
            model.load_state_dict(state)
        pred = predict(model, data, args.device, logits, metrics)
        yield gamma, model, pred, metrics
