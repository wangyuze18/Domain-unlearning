"""ADU with fixed text features and the authors' visual prompts, DDL and InstaPG."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LRScheduler, _LRScheduler

from method.data import OfficeHome
from officehome import DOMAINS

ROOT = Path(__file__).resolve().parent
ADU = ROOT / "adu"
sys.path[:0] = [str(ADU), str(ROOT / "dassl")]

from clip import clip
from dassl.config import get_cfg_default
from dassl.data.transforms import build_transform
from dassl.optim import build_lr_scheduler, build_optimizer
from dassl.utils import set_random_seed
from engine.trainer import TrainerDF
from train_loop import extend_cfg
from trainers.independent_VLAdapter_Prompt import load_clip_to_cpu


class VisualADU(nn.Module):
    def __init__(self, backbone, classnames):
        super().__init__()
        backbone.requires_grad_(False)
        tokens = clip.tokenize([f"a photo of a {name}" for name in classnames])
        text = backbone.encode_text(tokens.to(backbone.logit_scale.device))
        self.register_buffer("text", F.normalize(text, dim=-1))
        self.register_buffer("scale", backbone.logit_scale.exp())
        self.image_encoder = backbone.visual
        for name, param in self.image_encoder.named_parameters():
            param.requires_grad_("VPT" in name or "cross_attn" in name)
        # Keep the original OfficeHomeDF head and the TrainerDF output format.
        self.domain_classifier = nn.Linear(text.size(1), len(DOMAINS) * len(classnames)).to(text)

    def forward(self, images):
        features, _ = self.image_encoder(images.to(self.text.dtype))
        features = F.normalize(features, dim=-1)
        logits = self.scale * features @ self.text.T
        return logits, features, self.text, self.domain_classifier(features), None


class Trainer(TrainerDF):
    def __init__(self, cfg, data, rows):
        self.dm = SimpleNamespace(dataset=data)
        self.rows = rows
        super().__init__(cfg)

    def build_data_loader(self):
        data = self.dm.dataset
        cfg = self.cfg
        self.lab2cname = dict(enumerate(data.classnames))
        self.train_loader_x = data.loader(
            self.rows,
            build_transform(cfg),
            cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
            cfg.DATALOADER.NUM_WORKERS,
            shuffle=True,
            with_domain=True,
        )
        self.val_loader = None
        self.test_loader = data.loader(
            [row for d in DOMAINS for row in data.val[d]],
            build_transform(cfg, is_train=False),
            cfg.DATALOADER.TEST.BATCH_SIZE,
            cfg.DATALOADER.NUM_WORKERS,
            with_domain=True,
        )

    def build_model(self):
        backbone = load_clip_to_cpu(self.cfg).to(self.device)
        self.model = VisualADU(backbone, self.dm.dataset.classnames)
        self.optim = build_optimizer(self.model, self.cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, self.cfg.OPTIM)
        self.register_model("VisualADU", self.model, self.optim, self.sched)


def _scheduler_init(self, optimizer, last_epoch=-1, verbose=False):
    # Dassl passes the deprecated verbose argument, removed in PyTorch 2.7.
    LRScheduler.__init__(self, optimizer, last_epoch)


def config(train, test, folder):
    cfg = get_cfg_default()
    extend_cfg(
        cfg,
        SimpleNamespace(
            forget_domains=[train.forget],
            seed=train.seed,
            eval_only=False,
            use_domain_cls_loss=True,
            is_domain_divided=True,
            csv_file_path=str(folder / "adu.csv"),
            mmd_weight=train.mmd_weight,
            domainloss_weight=train.domainloss_weight,
        ),
    )
    cfg.merge_from_file(str(ADU / "configs/datasets/office_home_df.yaml"))
    cfg.merge_from_file(str(ADU / "configs/trainers/vit_b16_ep50.yaml"))
    cfg.TRAINER.NAME = "IVLP_VL_Adapter_Prompt"
    cfg.OUTPUT_DIR = str(folder)
    cfg.TRAINER.IVLP.N_CTX_TEXT = 0
    cfg.TRAINER.IVLP.PROMPT_DEPTH_TEXT = 0
    cfg.SEED = train.seed
    cfg.OPTIM.MAX_EPOCH = train.epochs
    cfg.OPTIM.LR = train.lr
    cfg.DATALOADER.TRAIN_X.BATCH_SIZE = train.batch_size
    cfg.DATALOADER.TEST.BATCH_SIZE = test.batch_size
    cfg.DATALOADER.NUM_WORKERS = train.num_workers
    cfg.freeze()
    return cfg


def run(args, train, test, state, folders):
    if args.device != "cuda":
        raise ValueError("The original ADU uses FP16 on CUDA")
    data = OfficeHome(args.data, train)
    for gamma, folder in folders.items():
        set_random_seed(train.seed)
        forget, retain, metrics = data.support(gamma)
        with (
            patch.object(clip, "_download", return_value=str(args.weights)),
            patch.object(_LRScheduler, "__init__", _scheduler_init),
        ):
            trainer = Trainer(config(train, test, folder), data, forget + retain)
        if state is None:
            # Skip the upstream after_epoch hook that unconditionally saves weights.
            for trainer.epoch in range(train.epochs):
                trainer.run_epoch()
        else:
            trainer.model.load_state_dict(state)
        trainer.test()
        # Evaluation is sequential across all domains and the full vocabulary.
        y = np.asarray(trainer.evaluator._y_true)
        pred = np.asarray(trainer.evaluator._y_pred)
        predictions = {}
        start = 0
        for d in DOMAINS:
            end = start + len(data.val[d])
            predictions[d] = {"preds": pred[start:end], "labels": y[start:end]}
            start = end
        yield gamma, trainer.model, predictions, metrics | trainer.metrics_dict
