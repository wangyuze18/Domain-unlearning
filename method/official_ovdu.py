"""Run the authors' Office-Home TMS pipeline without the launcher's unconditional save."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import open_clip
import torch
import torch.nn.functional as F

from method.data import OfficeHome

sys.path.insert(0, str(Path(__file__).resolve().parent / "ovdu/OVDU"))
import preference_unlearning as ovdu
from TMS import tms


def train_tms(model, forget, retain, text, options):
    # The upstream loop multiplies tms_loss by 0.5. Keep its optimizer and Fisher code.
    loss = tms.tms_loss
    scale = options.lambda_pref / 0.5

    def preference(*args):
        return scale * loss(*args, m_confuse=options.m_confuse)

    with patch.object(tms, "tms_loss", preference):
        history, ar, af = ovdu.train(model, forget, retain, text, options, options.device)
    for epoch in history:
        epoch["L_tms"] /= scale
    return history, ar, af


def run(args, train, test, state, folders):
    torch.manual_seed(train.seed)
    data = OfficeHome(args.data, train)
    options = SimpleNamespace(
        **vars(train),
        device=args.device,
        dataset="officehome",
        model=ovdu.DEFAULT_MODEL,
        forget_domain=train.forget,
        ce_only=False,
    )
    model, _, transform = open_clip.create_model_and_transforms(
        ovdu.DEFAULT_MODEL, pretrained=str(args.weights), weights_only=False
    )
    model.to(args.device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(ovdu.DEFAULT_MODEL)(
        [f"a photo of {name}" for name in data.classnames]
    )
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(args.device)), dim=-1)
    loaders = {
        d: data.loader(rows, transform, test.batch_size, test.num_workers)
        for d, rows in data.val.items()
    }
    baseline = ovdu.predict(model, loaders, text, args.device)
    if len(folders) > 1:
        initial = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    for gamma in folders:
        forget, retain, metrics = data.support(gamma)
        if state is None:
            if len(folders) > 1:
                model.visual.load_state_dict(initial)
            f = data.loader(forget, transform, train.batch_size, train.num_workers, shuffle=True)
            r = data.loader(retain, transform, train.batch_size, train.num_workers, shuffle=True)
            options.fisher_threshold = train.fisher_threshold
            if options.fisher_threshold is None:
                options.fisher_threshold = ovdu.default_threshold(options, gamma)
            history, ar, af = train_tms(model, f, r, text, options)
            metrics.update(
                history=history,
                alpha_retain=ar,
                alpha_forget=af,
                threshold=options.fisher_threshold,
            )
        else:
            model.load_state_dict(state)
        pred = ovdu.predict(model, loaders, text, args.device)
        metrics.update(
            ovdu._config_metrics(
                pred, baseline, [train.forget], data.others, metrics["seen"], metrics["heldout"]
            )
        )
        yield gamma, model, pred, metrics
