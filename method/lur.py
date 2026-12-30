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


def run(args, data, state, runs):
    from method.engine import predict, visual_runs
    from method.lur.model import load_clip
    from method.lur.training import train_lur

    cfg = data.cfg
    with _fp32(args.device):
        model = load_clip(args.weights, data.classnames, args.device)
    # 旧权重只保存投影层时，从预训练视觉塔补齐其余参数。余弦预测无需 scale。
    editable = "visual"
    if state is not None:
        state = {k: v for k, v in state.items() if k != "scale"}
        if state.keys() == {"proj", "text"}:
            editable = "visual.proj"
            state = {**model.state_dict(), editable: state["proj"], "text": state["text"]}
        model.load_state_dict(state)
    for gamma, _, loader, metrics in visual_runs(model, runs, cfg):
        with _fp32(args.device):
            if state is None:
                metrics["history"] = train_lur(model, loader, cfg, args.device)
            pred = predict(model, data, args.device, model, metrics)
        metrics["editable"] = editable
        yield gamma, model, pred, metrics
