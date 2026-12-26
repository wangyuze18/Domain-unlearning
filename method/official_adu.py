"""Use ADU's own OfficeHomeDF loader, prompts, training updates and evaluation."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from torch.optim.lr_scheduler import LRScheduler, _LRScheduler

ROOT = Path(__file__).resolve().parent
ADU = ROOT / "adu"
sys.path[:0] = [str(ADU), str(ROOT / "dassl")]

from clip import clip
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from dassl.utils import set_random_seed
from train_loop import extend_cfg


def _scheduler_init(self, optimizer, last_epoch=-1, verbose=False):
    # Dassl passes the deprecated verbose argument, removed in PyTorch 2.7.
    LRScheduler.__init__(self, optimizer, last_epoch)


def run(args, train, test, state, folders):
    if args.device != "cuda":
        raise ValueError("The original ADU uses FP16 on CUDA")
    folder = folders[1.0]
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
    cfg.DATASET.ROOT = str(args.data)
    cfg.DATASET.NUM_SHOTS = train.shots or -1
    cfg.SEED = train.seed
    cfg.OPTIM.MAX_EPOCH = train.epochs
    cfg.OPTIM.LR = train.lr
    cfg.DATALOADER.TRAIN_X.BATCH_SIZE = train.batch_size
    cfg.DATALOADER.TEST.BATCH_SIZE = test.batch_size
    cfg.DATALOADER.NUM_WORKERS = train.num_workers
    cfg.freeze()

    set_random_seed(train.seed)
    with (
        patch.object(clip, "_download", return_value=str(args.weights)),
        patch.object(_LRScheduler, "__init__", _scheduler_init),
    ):
        trainer = build_trainer(cfg)
    model = getattr(trainer.model, "module", trainer.model)
    if state is None:
        # The upstream after_epoch hook always saves weights. Keep the training epoch intact.
        for trainer.epoch in range(train.epochs):
            trainer.run_epoch()
    else:
        model.load_state_dict(state)
    trainer.test()
    # Dassl's sequential test loader returns samples in dataset order.
    y = np.asarray(trainer.evaluator._y_true)
    pred = np.asarray(trainer.evaluator._y_pred)
    domains = np.asarray([row.domain for row in trainer.dm.dataset.test])
    predictions = {
        name: {"preds": pred[domains == i], "labels": y[domains == i]}
        for i, name in enumerate(trainer.domain_list)
    }
    yield 1.0, model, predictions, trainer.metrics_dict
