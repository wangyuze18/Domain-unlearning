"""Run the authors' Office-Home TMS pipeline without the launcher's unconditional save."""

import sys
from pathlib import Path
from types import SimpleNamespace

import open_clip
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "ovdu/OVDU"))
import preference_unlearning as ovdu


def run(args, train, test, state, folders):
    torch.manual_seed(train.seed)
    options = SimpleNamespace(
        **vars(train),
        data_root=args.data / "office_home_dg",
        dataset="officehome",
        model=ovdu.DEFAULT_MODEL,
        forget_domain=train.forget,
        ce_only=False,
    )
    data = ovdu.DATASETS["officehome"]
    splits, val, names, factory = data.load(options)
    others = [d for d in data.DOMAINS if d != train.forget]
    model, _, transform = open_clip.create_model_and_transforms(
        ovdu.DEFAULT_MODEL, pretrained=str(args.weights), weights_only=False
    )
    model.to(args.device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(ovdu.DEFAULT_MODEL)([f"a photo of {name}" for name in names])
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(args.device)), dim=-1)
    loaders = {d: ovdu.make_loader(test, factory, rows, transform) for d, rows in val.items()}
    baseline = ovdu.predict(model, loaders, text, args.device)
    if len(folders) > 1:
        initial = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    shots = train.shots or sum(map(len, splits.values()))
    for gamma in folders:
        forget, retain, seen, heldout = ovdu.build_support(
            splits,
            train.forget,
            others,
            shots,
            gamma,
            train.class_seed,
        )
        metrics = {
            "seen": seen,
            "heldout": heldout,
            "n_forget": len(forget),
            "n_retain": len(retain),
        }
        if state is None:
            if len(folders) > 1:
                model.visual.load_state_dict(initial)
            f = ovdu.make_loader(train, factory, forget, transform, shuffle=True)
            r = ovdu.make_loader(train, factory, retain, transform, shuffle=True)
            options.fisher_threshold = train.fisher_threshold
            if options.fisher_threshold is None:
                options.fisher_threshold = ovdu.default_threshold(options, gamma)
            history, ar, af = ovdu.train(model, f, r, text, options, args.device)
            metrics.update(
                history=history,
                alpha_retain=ar,
                alpha_forget=af,
                threshold=options.fisher_threshold,
            )
        else:
            model.load_state_dict(state)
        pred = ovdu.predict(model, loaders, text, args.device)
        metrics.update(ovdu._config_metrics(pred, baseline, [train.forget], others, seen, heldout))
        yield gamma, model, pred, metrics
