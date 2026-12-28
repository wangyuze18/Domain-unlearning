"""Learning to Unlearn while Retaining (ICCV 2025), adapted to Office-Home."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from method.engine import predict, train_epochs


def _domain_ce(logits, labels, domains):
    """Average samples within domains, then give each domain in this batch equal weight."""
    if not len(labels):
        raise ValueError("LUR needs both forget and retain samples in each batch")
    values = F.cross_entropy(logits, labels, reduction="none")
    _, ids, counts = torch.unique(domains, return_inverse=True, return_counts=True)
    return (values / counts[ids]).sum() / counts.numel()


def lur_loss(model, inputs, labels, domains, forget, *, alpha, lambda_f=1.0, first_order=False):
    """Compute CE_r(theta) - lambda_f * CE_f(theta - alpha * grad CE_r(theta)).

    Both logged CE terms are positive. Only the outer optimizer updates the model.
    """
    retain = ~forget
    # Only the retain pass needs a second derivative through ViT attention.
    # Fused SDPA kernels may not implement double backward.
    attention = sdpa_kernel(SDPBackend.MATH) if alpha and not first_order else nullcontext()
    with attention:
        loss_r = _domain_ce(model(inputs[retain]), labels[retain], domains[retain])
    if alpha:
        params = dict(model.visual.named_parameters(prefix="visual"))
        # Reuse loss_r in the outer objective even when taking the first-order shortcut.
        grads = torch.autograd.grad(
            loss_r, tuple(params.values()), create_graph=not first_order, retain_graph=True
        )
        fast = {name: torch.add(p, g, alpha=-alpha) for (name, p), g in zip(params.items(), grads)}
        del grads
        logits_f = functional_call(model, fast, (inputs[forget],))
    else:
        logits_f = model(inputs[forget])  # NegGrad+
    loss_f = _domain_ce(logits_f, labels[forget], domains[forget])
    return {"L_retain": loss_r, "L_forget": loss_f, "L_total": loss_r - lambda_f * loss_f}


class VisualLUR(nn.Module):
    """Train CLIP's entire visual tower against fixed text features and temperature."""

    def __init__(self, visual, text, scale):
        super().__init__()
        self.visual = visual.requires_grad_(True)
        self.register_buffer("text", text.detach())
        self.register_buffer("scale", scale.detach())

    def forward(self, images):
        image = F.normalize(self.visual(images), dim=-1)
        return self.scale * image @ self.text.T


@torch.no_grad()
def load_clip(weights, classnames, device):
    import open_clip

    # Read the verified OpenAI archive directly, avoiding a second in-memory file buffer.
    clip = open_clip.load_openai_model(str(weights), device=device, precision="fp32")
    clip.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16-quickgelu")
    tokens = tokenizer([f"a photo of {label}" for label in classnames])
    text = F.normalize(clip.encode_text(tokens.to(device)), dim=-1)
    return VisualLUR(clip.visual, text, clip.logit_scale.exp())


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
