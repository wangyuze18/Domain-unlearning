"""Train or evaluate ADU and OVDU on Office-Home."""

import argparse
import os
from pathlib import Path

import numpy as np
import yaml

from officehome import CLIP_SHA256, DOMAINS, atomic_json, sha256

CONFIG = Path(__file__).resolve().parent / "config"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
PAPER_SETTINGS = {
    "adu": {
        "epochs": (50,),
        "lr": (0.0025,),
        "batch_size": (64,),
        "domainloss_weight": (30,),
        "mmd_weight": (10,),
        "shots": (1, 2, 4, 8, 16),
    },
    "ovdu": {
        "epochs": (10,),
        "lr": (1e-5,),
        "batch_size": (64,),
        "weight_decay": (0.01,),
        "shots": (1, 4, 8),
        "lambda_pref": (0.5, 1, 2, 5),
        "m_confuse": (0.3, 0.5, 0.75),
        "fisher_threshold": (None, 0.15, 0.3, 0.5, 0.7),
    },
}


def read_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=("adu", "ovdu"))
    p.add_argument("--config", type=Path, help="override values in the method's train.yaml")
    p.add_argument("--test-config", type=Path, help="replace the method's test.yaml")
    p.add_argument("--test", type=Path, metavar="FINAL.PT", help="evaluate without training")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--weights", type=Path, default=Path("weights/ViT-B-16.pt"))
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1 or cpu (OVDU)")
    group = p.add_argument_group("training overrides", argument_default=argparse.SUPPRESS)
    group.add_argument("--forget", choices=DOMAINS)
    group.add_argument("--shots", type=int, help="images per domain and seen class")
    group.add_argument("--seed", type=int)
    group.add_argument("--class-seed", type=int)
    group.add_argument("--gamma", "--class-fraction", type=float, nargs="+", choices=FRACTIONS)
    group.add_argument("--save-model", action=argparse.BooleanOptionalAction)
    args = p.parse_args(argv)
    root = CONFIG / args.method
    test = argparse.Namespace(**read_config(args.test_config or root / "test.yaml"))
    if not hasattr(test, "num_workers"):
        test.num_workers = 4
    if test.batch_size < 1 or not isinstance(test.save_predictions, bool):
        p.error("invalid batch_size or save_predictions in test configuration")
    keys = ("forget", "shots", "seed", "class_seed", "gamma", "save_model")
    overrides = {k: vars(args)[k] for k in keys if k in vars(args)}
    if args.test:
        if overrides or args.config:
            p.error("--test uses the training configuration saved in the checkpoint")
        if not args.test.is_file():
            p.error(f"No checkpoint at {args.test}. Train with --save-model first.")
        return args, None, test

    settings = read_config(root / "train.yaml")
    if args.config:
        custom = read_config(args.config)
        if not isinstance(custom, dict) or custom.keys() - settings.keys():
            p.error("expected a mapping of known training settings")
        settings.update(custom)
    settings.update(overrides)
    for key, choices in PAPER_SETTINGS[args.method].items():
        if isinstance(settings[key], bool) or settings[key] not in choices:
            p.error(f"{args.method} {key} must be one of {choices}")
    cfg = argparse.Namespace(**settings)
    if any(
        type(settings[k]) is not int
        for k in ("shots", "epochs", "batch_size", "num_workers", "seed", "class_seed")
    ):
        p.error("shots, epochs, batch size, number of workers and seeds must be integers")
    if cfg.forget not in DOMAINS or cfg.batch_size < 1 or cfg.num_workers < 0:
        p.error("invalid domain, batch size or number of workers")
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


def output_folders(args, cfg):
    if args.test:
        return {cfg.gamma[0]: args.output or args.test.parent / "test"}
    base = (
        (args.output or Path("outputs")) / args.method / cfg.forget / f"n{cfg.shots}_seed{cfg.seed}"
    )
    return {g: base / f"cf{g:g}" for g in cfg.gamma}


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
    if args.test:
        report["evaluated_checkpoint"] = str(args.test)
    elif cfg.save_model:
        import torch

        torch.save(
            {"method": args.method, "train": vars(cfg), "state_dict": model.state_dict()},
            folder / "final.pt",
        )
    atomic_json(folder / "metrics.json", report)
    print("Top-1 (%)", accuracy, "\nResults", folder, flush=True)


def main():
    args, cfg, test = parse()
    if args.device.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device.split(":")[1]
        args.device = "cuda"
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check --device.")
    if not (args.data / "office_home_dg").is_dir():
        raise FileNotFoundError("Run python officehome.py data/OfficeHome.zip first.")
    if sha256(args.weights) != CLIP_SHA256:
        raise ValueError("Expected the OpenAI ViT-B/16 weights")
    state = None
    if args.test:
        saved = torch.load(args.test, map_location="cpu", weights_only=True)
        if saved["method"] != args.method:
            raise ValueError("Checkpoint and --method disagree")
        cfg = argparse.Namespace(**saved["train"])
        state = saved["state_dict"]
        if args.method == "adu" and "text" not in state:
            raise ValueError("This ADU checkpoint predates the fixed text template. Retrain ADU.")

    folders = output_folders(args, cfg)
    for folder in folders.values():
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} is not empty. Select a different --output.")
    from method.data import OfficeHome

    data = OfficeHome(args.data, cfg, test)
    if args.method == "adu":
        from method.official_adu import run
    else:
        from method.official_ovdu import run

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    runs = ((g, folder, *data.training(g)) for g, folder in folders.items())
    for gamma, model, predictions, metrics in run(args, data, state, runs):
        single = argparse.Namespace(**(vars(cfg) | {"gamma": [gamma]}))
        save_run(folders[gamma], args, single, test, model, predictions, metrics)


if __name__ == "__main__":
    main()
