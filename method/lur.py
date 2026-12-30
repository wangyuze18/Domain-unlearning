"""Learning to Unlearn while Retaining (ICCV 2025) with cosine logits."""

from contextlib import contextmanager
from pathlib import Path

# This public module also owns the implementation in the same-named directory.
__path__ = [str(Path(__file__).with_suffix(""))]


@contextmanager
def _fp32(device):
    """Disable TF32 for LUR without changing other methods' CUDA settings."""
    if not str(device).startswith("cuda"):
        yield
        return
    import torch

    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous


def _pooled_metrics(predictions, forget, retain):
    """Report sample-weighted accuracy on each side alongside the per-domain metrics."""

    def accuracy(domains):
        correct = sum(
            int((predictions[d]["preds"] == predictions[d]["labels"]).sum()) for d in domains
        )
        return 100 * correct / sum(len(predictions[d]["labels"]) for d in domains)

    f, r = accuracy(forget), accuracy(retain)
    hm = 2 * (100 - f) * r / (100 - f + r) if 100 - f + r else 0.0
    return {"F": f, "R": r, "HM": hm}


def run(args, data, state, runs):
    from method.engine import predict
    from method.evaluation import config_metrics
    from method.lur.model import load_clip
    from method.lur.training import train_lur

    cfg = data.cfg
    with _fp32(args.device):
        model = load_clip(args.weights, data.classnames, args.device)
    initial = None
    if state is None and len(cfg.gamma) > 1:
        initial = {k: v.to("cpu", copy=True) for k, v in model.visual.state_dict().items()}
    # Old full-ViT and projection-only checkpoints included a positive logit scale.
    # Cosine evaluation needs only the visual weights and normalized text features.
    if state is not None and "scale" in state:
        state = {key: value for key, value in state.items() if key != "scale"}
    legacy = state is not None and state.keys() == {"proj", "text"}
    if legacy:
        # Old projection-only checkpoints used the untouched pretrained ViT backbone.
        state = {
            **model.state_dict(),
            "visual.proj": state["proj"],
            "text": state["text"],
        }
    for gamma, _, loader, metrics in runs:
        if state is None and initial is not None:
            model.visual.load_state_dict(initial)
        with _fp32(args.device):
            baseline = predict(model, data, args.device, model)
            if state is None:
                metrics["history"] = train_lur(model, loader, cfg, args.device)
            else:
                model.load_state_dict(state)
            pred = predict(model, data, args.device, model)
        metrics["editable"] = "visual.proj" if legacy else "visual"
        metrics["pooled"] = _pooled_metrics(pred, cfg.forget, data.others)
        metrics.update(
            config_metrics(
                pred, baseline, cfg.forget, data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
