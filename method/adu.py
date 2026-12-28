"""ADU training and evaluation entry point."""

from pathlib import Path

# This public module also owns the implementation in the same-named directory.
__path__ = [str(Path(__file__).with_suffix(""))]


def run(args, data, state, runs):
    import torch

    from method.adu.evaluation import evaluate
    from method.adu.model import VisualADU, load_clip_to_cpu
    from method.adu.training import train_adu
    from method.engine import predict

    if torch.device(args.device).type != "cuda":
        raise ValueError("The original ADU uses FP16 on CUDA")
    cfg = data.cfg
    for gamma, folder, loader, metrics in runs:
        model = VisualADU(
            load_clip_to_cpu(args.weights).to(args.device), data.classnames, len(data.domains)
        )
        if state is None:
            metrics["history"] = train_adu(model, loader, cfg, args.device)
        else:
            model.load_state_dict(state)
        predictions = predict(model, data, args.device, model.class_logits)
        metrics.update(evaluate(predictions, cfg.forget, folder))
        yield gamma, model, predictions, metrics
