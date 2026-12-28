"""ADU visual prompting, domain classification and pairwise MMD in PyTorch."""

import csv
from itertools import combinations

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, SequentialLR

from method.adu.clip import clip
from method.adu.utils.loss_fn import Entropy
from method.engine import predict, train_epochs
from officehome import DOMAINS

# The visual-only ViT-B/16 design used by the original Office-Home runs.
DESIGN = {
    "trainer": "IVLP_VL_Adapter_Prompt",
    "vision_depth": 9,
    "vision_ctx": 8,
    "language_depth": 0,
    "language_ctx": 0,
    "use_classtoken": False,
    "use_cross_attention": True,
    "independent_cross_attention": False,
    "independent_learnable_vision": True,
    "insert_layer": 9,
}


def load_clip_to_cpu(weights):
    try:
        state = torch.jit.load(str(weights), map_location="cpu").eval().state_dict()
    except RuntimeError:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    return clip.build_model(state, DESIGN)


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
        # Preserve the original OfficeHomeDF head and checkpoint keys.
        self.domain_classifier = nn.Linear(text.size(1), len(DOMAINS) * len(classnames)).to(text)

    def forward(self, images):
        features, _ = self.image_encoder(images.to(self.text.dtype))
        features = F.normalize(features, dim=-1)
        logits = self.scale * features @ self.text.T
        return logits, self.domain_classifier(features)

    def class_logits(self, images):
        return self(images)[0]


def pairwise_mmd(features, domains):
    """Average biased Gaussian MMD over domain pairs with at least two samples each."""

    def kernel(x, y, sigma):
        xx = x.square().sum(1, keepdim=True)
        yy = y.square().sum(1, keepdim=True).T
        distance = xx + yy - 2 * (x @ y.T)
        return torch.exp(-distance / (2 * sigma.square()))

    total = features.new_zeros(())
    count = 0
    for a, b in combinations(domains.unique(), 2):
        # Index each pair separately to preserve the accumulation order in backward.
        x, y = features[domains == a], features[domains == b]
        if len(x) < 2 or len(y) < 2:
            continue
        with torch.no_grad():
            sigma = torch.cdist(x, y).median()
        xx = kernel(x, x, sigma)
        yy = kernel(y, y, sigma)
        xy = kernel(x, y, sigma)
        total += xx.mean() + yy.mean() - 2 * xy.mean()
        count += 1
    return total / count if count else total


def optimizer_and_scheduler(model, cfg):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
    )
    warmup = ConstantLR(optimizer, factor=cfg.warmup_lr / cfg.lr, total_iters=cfg.warmup_epochs)
    # Restart the cosine clock after warmup, retaining the full 50-epoch period.
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    return optimizer, scheduler


def train_adu(model, loader, cfg, device):
    optimizer, scheduler = optimizer_and_scheduler(model, cfg)
    entropy = Entropy()

    def objective(images, labels, domains, forget):
        logits, domain_logits = model(images)
        retain_ce = F.cross_entropy(logits[~forget], labels[~forget])
        forget_entropy = entropy(logits[forget])
        # ADU uses the raw domain ID as target and computes MMD on FP32 domain logits.
        mmd = pairwise_mmd(domain_logits.float(), domains) * cfg.mmd_weight
        ddl = F.cross_entropy(domain_logits, domains) * cfg.domainloss_weight
        domain_loss = ddl - mmd
        loss = retain_ce - forget_entropy
        loss += domain_loss  # Preserve the original FP16 accumulation.
        return {
            "L_retain": retain_ce,
            "L_forget": forget_entropy,
            "L_domain": domain_loss,
            "L_total": loss,
        }

    return train_epochs(model, loader, cfg, device, optimizer, objective, scheduler=scheduler)


def evaluate(predictions, forget, folder):
    """ADU pools samples across domains for A and F, and reports percentages."""
    correct = {d: int((p["preds"] == p["labels"]).sum()) for d, p in predictions.items()}
    counts = {d: len(p["labels"]) for d, p in predictions.items()}

    def accuracy(domains):
        return sum(correct[d] for d in domains) / sum(counts[d] for d in domains)

    retain_acc = accuracy([d for d in DOMAINS if d not in forget])
    forget_acc = accuracy(forget)
    error = 1 - forget_acc
    denom = retain_acc + error
    harmonic = 2 * retain_acc * error / denom if denom else 0.0

    # Match the original CSV's row names, precision and space-terminated column name.
    specific = ", ".join(f"{100 * accuracy([d]):.3f}" for d in forget)
    with (folder / "adu.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["", " ".join(forget) + " "])
        writer.writerow(["Prv Acc.", round(100 * retain_acc, 3)])
        writer.writerow(["Del Err.", round(100 * error, 3)])
        writer.writerow(["Del Acc.", round(100 * forget_acc, 3)])
        writer.writerow(["Specific Acc.", f"({specific})"])
    return {"A": 100 * retain_acc, "F": 100 * error, "H": 100 * harmonic}


def run(args, data, state, runs):
    if args.device != "cuda":
        raise ValueError("The original ADU uses FP16 on CUDA")
    cfg = data.cfg
    for gamma, folder, loader, metrics in runs:
        model = VisualADU(load_clip_to_cpu(args.weights).to(args.device), data.classnames)
        if state is None:
            metrics["history"] = train_adu(model, loader, cfg, args.device)
        else:
            model.load_state_dict(state)
        predictions = predict(model, data, args.device, model.class_logits)
        metrics.update(evaluate(predictions, cfg.forget, folder))
        yield gamma, model, predictions, metrics
