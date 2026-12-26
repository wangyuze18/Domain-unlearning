"""Run the authors' Office-Home TMS pipeline without the launcher's unconditional save."""

import sys
from itertools import islice, tee
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import open_clip
import torch
import torch.nn.functional as F

from officehome import DOMAINS

sys.path.insert(0, str(Path(__file__).resolve().parent / "ovdu/OVDU"))
import preference_unlearning as ovdu
from TMS import tms


def tms_views(loader, forget_domain):
    """Expose the two iterables TMS expects without reading a batch twice."""
    streams = {}
    passes = 0
    target = DOMAINS.index(forget_domain)
    sampler = loader.batch_sampler

    def split_batches():
        for step, batch in enumerate(loader):
            is_forget = batch["domain"] == target
            images, labels = batch["img"], batch["label"]
            pair = {}
            if step < len(sampler.forget):
                pair[True] = images[is_forget], labels[is_forget]
            if step < len(sampler.retain):
                pair[False] = images[~is_forget], labels[~is_forget]
            yield pair

    class Side:
        def __init__(self, forget, sampler):
            self.forget = forget
            self.sampler = sampler
            self.dataset = torch.utils.data.Subset(loader.dataset, sampler.sampler.indices)

        def __len__(self):
            return len(self.sampler)

        def __iter__(self):
            nonlocal passes
            if not streams:
                # TMS makes one preliminary Fisher pass. Replay that order at epoch 1.
                if passes == 1:
                    loader.generator.manual_seed(loader.generator.initial_seed())
                streams[True], streams[False] = tee(split_batches())
                passes += 1
            # TMS cycles the short side itself and needs its true size for Fisher and CE.
            for pair in islice(streams.pop(self.forget), len(self)):
                yield pair.pop(self.forget)  # release tensors even while tee buffers the pair

    return Side(True, sampler.forget), Side(False, sampler.retain)


def train_tms(model, loader, text, options):
    # The upstream loop multiplies tms_loss by 0.5. Keep its optimizer and Fisher code.
    loss = tms.tms_loss
    scale = options.lambda_pref / 0.5

    def preference(*args):
        return scale * loss(*args, m_confuse=options.m_confuse)

    forget, retain = tms_views(loader, options.forget_domain)
    with patch.object(tms, "tms_loss", preference):
        history, ar, af = ovdu.train(model, forget, retain, text, options, options.device)
    for epoch in history:
        epoch["L_tms"] /= scale
    return history, ar, af


def run(args, data, state, runs):
    train = data.cfg
    torch.manual_seed(train.seed)
    options = SimpleNamespace(
        **vars(train),
        device=args.device,
        dataset="officehome",
        model=ovdu.DEFAULT_MODEL,
        forget_domain=train.forget,
        ce_only=False,
    )
    model = open_clip.create_model(
        ovdu.DEFAULT_MODEL, pretrained=str(args.weights), weights_only=False
    )
    model.to(args.device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(ovdu.DEFAULT_MODEL)(
        [f"a photo of {name}" for name in data.classnames]
    )
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(args.device)), dim=-1)

    def predict():
        batches = ((b["img"], b["label"]) for b in data.test_loader)
        result = ovdu.predict(model, {"all": batches}, text, args.device)
        return data.predictions(**result["all"])

    baseline = predict()
    if len(train.gamma) > 1:
        initial = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    for gamma, _, loader, metrics in runs:
        if state is None:
            if len(train.gamma) > 1:
                model.visual.load_state_dict(initial)
            options.fisher_threshold = train.fisher_threshold
            if options.fisher_threshold is None:
                options.fisher_threshold = ovdu.default_threshold(options, gamma)
            history, ar, af = train_tms(model, loader, text, options)
            metrics.update(
                history=history,
                alpha_retain=ar,
                alpha_forget=af,
                threshold=options.fisher_threshold,
            )
        else:
            model.load_state_dict(state)
        pred = predict()
        metrics.update(
            ovdu._config_metrics(
                pred, baseline, [train.forget], data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
