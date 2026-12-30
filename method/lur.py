"""Learning to Unlearn while Retaining (ICCV 2025) on Office-Home."""

from pathlib import Path

# This public module also owns the implementation in the same-named directory.
__path__ = [str(Path(__file__).with_suffix(""))]


def run(args, data, state, runs):
    from method.engine import predict
    from method.evaluation import config_metrics
    from method.lur.model import load_clip
    from method.lur.training import train_lur

    cfg = data.cfg
    model = load_clip(args.weights, data.classnames, args.device)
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
        if state is None and initial is not None:
            model.visual.load_state_dict(initial)
        baseline = predict(model, data, args.device, model)
        if state is None:
            metrics["history"] = train_lur(model, loader, cfg, args.device)
            model.zero_grad(set_to_none=True)
        else:
            model.load_state_dict(state)
        pred = predict(model, data, args.device, model)
        metrics["editable"] = "visual.proj" if legacy else "visual"
        metrics.update(
            config_metrics(
                pred, baseline, cfg.forget, data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
