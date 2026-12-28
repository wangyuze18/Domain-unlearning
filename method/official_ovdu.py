"""OVDU with the authors' Fisher mask, TMS loss and seen/unseen metrics."""

from contextlib import contextmanager
from itertools import islice, tee

import open_clip
import torch
import torch.nn.functional as F

from method.engine import predict, train_epochs
from method.ovdu.OVDU.evaluation import _config_metrics
from method.ovdu.OVDU.TMS import tms
from officehome import DOMAINS

MODEL = "ViT-B-16-quickgelu"


@contextmanager
def fisher_views(loader, forget):
    """Read the paired loader once without cycling either side for the Fisher pass."""
    targets = torch.tensor([DOMAINS.index(d) for d in forget])
    sampler = loader.batch_sampler
    state = loader.generator.get_state()

    def split_batches():
        for step, batch in enumerate(loader):
            mask = torch.isin(batch["domain"], targets)
            images, labels = batch["img"], batch["label"]
            pair = {}
            if step < len(sampler.forget):
                pair[True] = images[mask], labels[mask]
            if step < len(sampler.retain):
                pair[False] = images[~mask], labels[~mask]
            yield pair

    class Side:
        def __init__(self, stream, is_forget, size):
            self.stream = stream
            self.is_forget = is_forget
            self.size = size

        def __len__(self):
            return self.size

        def __iter__(self):
            for pair in islice(self.stream, self.size):
                yield pair.pop(self.is_forget)  # Release this side while tee buffers the other.

    batches = split_batches()
    first, second = tee(batches)
    try:
        yield Side(first, True, len(sampler.forget)), Side(second, False, len(sampler.retain))
    finally:
        batches.close()  # The Fisher estimate can stop after the first ten batches.
        # Epoch one must use exactly the same shuffle as ADU.
        loader.generator.set_state(state)


def fisher_threshold(train):
    if train.fisher_threshold is not None:
        return train.fisher_threshold
    return 0.15 if train.forget == ["real_world"] else 0.3


def train_tms(model, loader, text, cfg, device):
    with fisher_views(loader, cfg.forget) as (forget, retain):
        mask = tms.fisher_mask(model, forget, retain, text, fisher_threshold(cfg), device)

    params = dict(model.named_parameters())
    masks = [(params[name], selected) for name, selected in mask.items()]
    optimizer = torch.optim.AdamW(
        [p for p, selected in masks if selected.any()], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    n_r = len(loader.batch_sampler.retain.sampler)
    n_f = len(loader.batch_sampler.forget.sampler)
    alpha_r, alpha_f = n_r / (n_r + n_f), n_f / (n_r + n_f)

    # Match the original 0.5 multiplier and unscale the logged epoch mean afterwards.
    scale = cfg.lambda_pref / 0.5
    backbone = None

    def capture(_module, _inputs, output):
        nonlocal backbone
        backbone = output

    def encode(images):
        nonlocal backbone
        projected = F.normalize(model.encode_image(images), dim=-1)
        features, backbone = backbone, None
        if features.ndim == 3:
            features = features[:, 0, :]
        return projected, F.normalize(features, dim=-1)

    def objective(images, labels, _domains, forget):
        yr, yf = labels[~forget], labels[forget]
        projected_r, zr = encode(images[~forget])
        projected_f, zf = encode(images[forget])
        retain_ce = alpha_r * F.cross_entropy(projected_r @ text.T, yr)
        forget_ce = alpha_f * F.cross_entropy(projected_f @ text.T, yf)

        same = yr[:, None] == yr[None, :]
        same.fill_diagonal_(False)
        count = same.float().sum(dim=1, keepdim=True).clamp(min=1)
        positive_sum = (zr[None, :, :] * same.float()[:, :, None]).sum(dim=1)
        positive_mean = F.normalize(positive_sum / count, dim=-1)
        preference = scale * tms.tms_loss(zr, positive_mean, zf, yr, yf, m_confuse=cfg.m_confuse)
        return {
            "L_retain": retain_ce,
            "L_forget": forget_ce,
            "L_tms": preference,
            "L_total": retain_ce - forget_ce + 0.5 * preference,
        }

    with model.visual.ln_post.register_forward_hook(capture):
        history = train_epochs(model, loader, cfg, device, optimizer, objective, masks=masks)
    for epoch in history:
        epoch["L_tms"] /= scale
    return history, alpha_r, alpha_f


def run(args, data, state, runs):
    cfg = data.cfg
    model = open_clip.create_model(MODEL, pretrained=str(args.weights), weights_only=False)
    model.to(args.device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(MODEL)([f"a photo of {name}" for name in data.classnames])
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(args.device)), dim=-1)

    def logits(images):
        return F.normalize(model.encode_image(images), dim=-1) @ text.T

    baseline = predict(model, data, args.device, logits)
    if len(cfg.gamma) > 1:
        initial = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    for gamma, _, loader, metrics in runs:
        if state is None:
            if len(cfg.gamma) > 1:
                model.visual.load_state_dict(initial)
            history, ar, af = train_tms(model, loader, text, cfg, args.device)
            metrics.update(history=history, alpha_retain=ar, alpha_forget=af)
        else:
            model.load_state_dict(state)
        pred = predict(model, data, args.device, logits)
        metrics["threshold"] = fisher_threshold(cfg)
        metrics.update(
            _config_metrics(
                pred, baseline, cfg.forget, data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
