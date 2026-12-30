"""Train or evaluate domain unlearning methods on registered image datasets."""

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import yaml

from data.common import CONFIG, atomic_json, default_seed, forget_domains, validate_seed
from data.mini_domainnet import MiniDomainNet
from data.officehome import OfficeHome
from data.pacs import PACS
from method import METHODS, get_method
from method.ovdu import BASE_MODEL, LARGE_MODEL

DEFAULT_WEIGHTS = Path("pretrain/clip-ViT-B-16/ViT-B-16.pt")
DATASETS = {"officehome": OfficeHome, "mini_domainnet": MiniDomainNet, "pacs": PACS}
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
PAPER_SETTINGS = {
    "adu": {
        "epochs": (50,),
        "lr": (0.0025,),
        "momentum": (0.9,),
        "weight_decay": (0.0005,),
        "warmup_epochs": (1,),
        "warmup_lr": (1e-5,),
        "batch_size": (64,),
        "domainloss_weight": (30,),
        "mmd_weight": (10,),
        "shots": ("all", 1, 2, 4, 8, 16),
    },
    "ovdu": {
        "model": (BASE_MODEL, LARGE_MODEL),
        "epochs": (10,),
        "lr": (1e-5,),
        "batch_size": (64,),
        "weight_decay": (0.01,),
        "shots": ("all", 1, 4, 8),
        "lambda_pref": (0.5, 1, 2, 5),
        "m_confuse": (0.3, 0.5, 0.75),
        "fisher_threshold": (None, 0.15, 0.3, 0.5, 0.7),
    },
    "lur": {
        "optim": ("adamw",),
        "logits": ("cosine",),
        "precision": ("fp32",),
    },
}


def read_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_shots(value):
    return "all" if value == "all" else int(value)


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Seeds CPU and all CUDA devices.


def test_settings(args):
    test = argparse.Namespace(**read_config(args.test_config or CONFIG / args.method / "test.yaml"))
    if not hasattr(test, "num_workers"):
        test.num_workers = 4
    if test.batch_size < 1 or not isinstance(test.save_predictions, bool):
        raise ValueError("invalid batch_size or save_predictions in test configuration")
    return test


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method", choices=tuple(METHODS), help="training method (inferred for evaluation)"
    )
    p.add_argument("--config", type=Path, help="override values in the method's train.yaml")
    p.add_argument("--test-config", type=Path, help="replace the method's test.yaml")
    p.add_argument("--model", type=Path, metavar="PATH", help="trained checkpoint for evaluation")
    p.add_argument("--evaluation", action="store_true", help="evaluate --model without training")
    p.add_argument("--test", type=Path, help=argparse.SUPPRESS)  # Older evaluation commands.
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="pretrained CLIP file")
    p.add_argument("--model-root", type=Path, default=Path("models"), help="saved model root")
    p.add_argument("--output", type=Path, help="directory for evaluation results")
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1 or cpu (OVDU/LUR)")
    group = p.add_argument_group("training overrides", argument_default=argparse.SUPPRESS)
    group.add_argument("--dataset", choices=tuple(DATASETS), help="default: officehome")
    group.add_argument("--forget", nargs="+", help="domains to forget jointly")
    group.add_argument(
        "--shots", type=parse_shots, metavar="N|all",
        help="use all training images or N images per domain and seen class",
    )
    group.add_argument("--seed", type=int, help="global seed (default from config/global.yaml)")
    group.add_argument("--gamma", "--class-fraction", type=float, nargs="+", choices=FRACTIONS)
    group.add_argument("--save-model", action=argparse.BooleanOptionalAction)
    lur = p.add_argument_group("LUR overrides", argument_default=argparse.SUPPRESS)
    lur.add_argument("--alpha", type=float, help="virtual retain step size (0 for NegGrad+)")
    lur.add_argument("--lambda-f", type=float, help="weight of the forget cross-entropy")
    lur.add_argument(
        "--first-order",
        action=argparse.BooleanOptionalAction,
        help="stop gradients through the inner gradient (default: full LUR)",
    )
    args = p.parse_args(argv)
    if args.test is not None:
        if args.model is not None:
            p.error("specify only one checkpoint path")
        args.model, args.evaluation = args.test, True
    if args.evaluation != (args.model is not None):
        p.error("use --model PATH and --evaluation together")
    lur_keys = ("alpha", "lambda_f", "first_order")
    keys = ("dataset", "forget", "shots", "seed", "gamma", "save_model", *lur_keys)
    overrides = {k: vars(args)[k] for k in keys if k in vars(args)}
    if args.evaluation:
        if overrides or args.config:
            p.error("--evaluation uses the training configuration saved in the checkpoint")
        if not args.model.is_file():
            p.error(f"No checkpoint at {args.model}. Train with --save-model first.")
        return args, None, None

    if not args.method:
        p.error("training requires --method")
    if args.method != "lur" and any(k in vars(args) for k in lur_keys):
        p.error("--alpha, --lambda-f and --first-order require --method lur")
    root = CONFIG / args.method
    try:
        test = test_settings(args)
    except ValueError as exc:
        p.error(str(exc))
    settings = {
        "dataset": "officehome", "seed": default_seed(), "evaluation_set": "all",
        **read_config(root / "train.yaml"),
    }
    custom = read_config(args.config) if args.config else {}
    if not isinstance(custom, dict):
        p.error("expected a mapping of training settings")
    if "class_seed" in settings or "class_seed" in custom:
        p.error("replace class_seed with seed, which now controls all sampling and training")
    if unknown := custom.keys() - settings.keys():
        p.error(f"unknown training settings: {', '.join(map(str, unknown))}")
    settings.update(custom)
    settings.update(overrides)
    if settings["evaluation_set"] != "all":
        p.error("evaluation always covers every image; remove the old evaluation_set setting")
    if not isinstance(settings["dataset"], str) or settings["dataset"] not in DATASETS:
        p.error(f"dataset must be one of {tuple(DATASETS)}")
    domains = DATASETS[settings["dataset"]].domains
    if "forget" not in overrides and "forget" not in custom and settings["forget"] == ["art"]:
        settings["forget"] = [domains[0]]
    for key, choices in PAPER_SETTINGS.get(args.method, {}).items():
        if isinstance(settings[key], bool) or settings[key] not in choices:
            p.error(f"{args.method} {key} must be one of {choices}")
    cfg = argparse.Namespace(**settings)
    try:
        validate_seed(cfg.seed)
        cfg.forget = forget_domains(cfg.forget, domains)
    except ValueError as exc:
        p.error(str(exc))
    if cfg.shots != "all" and (type(cfg.shots) is not int or cfg.shots < 1):
        p.error("shots must be 'all' or a positive integer")
    if any(type(settings[k]) is not int for k in ("epochs", "batch_size", "num_workers")):
        p.error("epochs, batch size and number of workers must be integers")
    if min(cfg.epochs, cfg.batch_size) < 1 or cfg.num_workers < 0:
        p.error("epochs and batch size must be positive, workers nonnegative")
    if args.method == "lur":
        for key in ("lr", "alpha", "lambda_f", "weight_decay", "eps"):
            value = settings[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                p.error(f"lur {key} must be a finite nonnegative number")
        if cfg.lr == 0 or cfg.eps == 0:
            p.error("lur requires positive lr and eps")
        if (
            not isinstance(cfg.betas, list)
            or len(cfg.betas) != 2
            or any(type(b) not in (int, float) or not 0 <= b < 1 for b in cfg.betas)
        ):
            p.error("lur betas must be two numbers in [0, 1)")
        if type(cfg.chunk) is not int or cfg.chunk < 1:
            p.error("lur chunk must be a positive integer")
        if not isinstance(cfg.first_order, bool):
            p.error("lur first_order must be a boolean")
    if not isinstance(cfg.save_model, bool):
        p.error("save_model must be a boolean")
    if (
        not isinstance(cfg.gamma, list)
        or not cfg.gamma
        or any(isinstance(g, bool) or g not in FRACTIONS for g in cfg.gamma)
    ):
        p.error(f"gamma must be a list of class fractions from {FRACTIONS}")
    if len(set(cfg.gamma)) != len(cfg.gamma):
        p.error("duplicate class fractions")
    return args, cfg, test


def load_checkpoint(args):
    """Read a checkpoint once and select its method before loading the evaluation settings."""
    import torch

    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("method") not in METHODS:
        raise ValueError("Checkpoint must identify a registered method")
    if args.method and args.method != saved["method"]:
        raise ValueError("Checkpoint and --method disagree")
    args.method = saved["method"]
    if not isinstance(saved.get("train"), dict) or not isinstance(saved.get("state_dict"), dict):
        raise ValueError("Checkpoint must contain train and state_dict")
    cfg = argparse.Namespace(**saved["train"])
    cfg.dataset = getattr(cfg, "dataset", "officehome")
    if args.method == "ovdu":
        cfg.model = getattr(cfg, "model", BASE_MODEL)
        if cfg.model not in PAPER_SETTINGS["ovdu"]["model"]:
            raise ValueError("Unknown OVDU model in checkpoint")
    # Retesting also covers all images, regardless of a checkpoint's historical protocol.
    cfg.evaluation_set = "all"
    if cfg.dataset not in DATASETS:
        raise ValueError("Unknown dataset in checkpoint")
    cfg.forget = forget_domains(cfg.forget, DATASETS[cfg.dataset].domains)
    state = saved["state_dict"]
    if args.method == "adu" and "text" not in state:
        raise ValueError("This ADU checkpoint predates the fixed text template. Retrain ADU.")
    return cfg, test_settings(args), state


def output_folders(args, cfg):
    if args.evaluation and args.output:
        return {cfg.gamma[0]: args.output}
    default_root = Path("outputs")
    if cfg.dataset != "officehome":
        default_root /= cfg.dataset
    base = (
        (args.output or default_root)
        / args.method
        / "+".join(cfg.forget)
        / f"n{cfg.shots}_seed{cfg.seed}"
    )
    folders = {g: base / f"cf{g:g}" for g in cfg.gamma}
    if args.evaluation:
        return {g: folder / "test" for g, folder in folders.items()}
    return folders


def checkpoint_path(args, cfg, history):
    """Group each completed run by method, training settings and optimizer step."""
    (gamma,) = cfg.gamma
    parts = ["+".join(cfg.forget), f"n{cfg.shots}", f"seed{cfg.seed}", f"cf{gamma:g}"]
    excluded = {"forget", "shots", "seed", "gamma", "save_model", "num_workers"}
    if args.method == "lur":
        # Keep the directory name short for multi-domain runs. These settings are fixed.
        excluded.update({"optim", "precision", "logits", "evaluation_set"})
    for name in sorted(vars(cfg).keys() - excluded):
        value = getattr(cfg, name)
        if isinstance(value, list):
            value = "-".join(map(str, value))
        parts.append(f"{name}-{'auto' if value is None else value}")
    step = sum(epoch["steps"] for epoch in history)
    return args.model_root / args.method / "_".join(parts) / f"checkpoints_step_{step}.py"


def save_run(folder, args, cfg, test, model, predictions, metrics):
    accuracy = {d: 100 * float(np.mean(p["preds"] == p["labels"])) for d, p in predictions.items()}
    report = {
        "method": args.method,
        "train": vars(cfg),
        "test": vars(test),
        "accuracy": accuracy,
        "metrics": metrics,
    }
    if test.save_predictions:
        arrays = {f"{d}_{k}": v for d, block in predictions.items() for k, v in block.items()}
        np.savez_compressed(folder / "predictions.npz", **arrays)
    if args.evaluation:
        report["evaluated_checkpoint"] = str(args.model)
    elif cfg.save_model:
        import torch

        path = checkpoint_path(args, cfg, metrics["history"])
        if path.exists():
            raise FileExistsError(f"{path} already exists. Select a different --model-root.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"method": args.method, "train": vars(cfg), "state_dict": model.state_dict()},
            path,
        )
        report["saved_checkpoint"] = str(path)
        print("Checkpoint", path, flush=True)
    atomic_json(folder / "metrics.json", report)
    print("Top-1 (%)", accuracy, "\nResults", folder, flush=True)


def main(argv=None):
    """Run the command line or accept an explicit argument list from Python."""
    args, cfg, test = parse(argv)
    if args.device.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device.split(":")[1]
        args.device = "cuda"
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check --device.")
    if not args.weights.is_file():
        raise FileNotFoundError(f"CLIP weights not found: {args.weights}")
    state = None
    if args.evaluation:
        cfg, test, state = load_checkpoint(args)

    folders = output_folders(args, cfg)
    for folder in folders.values():
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} is not empty. Select a different --output.")
    from data.dataloader import DomainUnlearningDataLoader

    seed_everything(cfg.seed)
    dataset = DATASETS[cfg.dataset](args.data)
    data = DomainUnlearningDataLoader(dataset, cfg, test)
    run = get_method(args.method)

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    def runs():
        # A fraction run alone must start with the same RNG state as in a sweep.
        for gamma, folder in folders.items():
            seed_everything(cfg.seed)
            if args.evaluation:
                _, _, metrics = data.split(gamma)
                yield gamma, folder, None, metrics
            else:
                yield gamma, folder, *data.training(gamma)

    for gamma, model, predictions, metrics in run(args, data, state, runs()):
        single = argparse.Namespace(**(vars(cfg) | {"gamma": [gamma]}))
        save_run(folders[gamma], args, single, test, model, predictions, metrics)


if __name__ == "__main__":
    main()
