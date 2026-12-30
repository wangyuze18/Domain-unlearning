"""Targeted Manifold Scattering for CLIP."""

import torch
import torch.nn.functional as F

from method.engine import train_epochs
from method.ovdu.fisher import fisher_mask, fisher_threshold, fisher_views


def tms_loss(zr, positive_mean, zf, yr, yf, m_confuse):
    """让保留样本更接近同类保留中心，同时引导遗忘样本靠近异类保留样本。"""
    matched = yr[:, None] == yf[None, :]
    positive = (zr * positive_mean).sum(dim=1, keepdim=True)
    pairs = zr @ zf.T
    preference = -F.logsigmoid(0.1 * (positive - pairs))
    retain = preference.masked_fill(~matched, 0).sum() / matched.sum().clamp_min(1)

    # 每个遗忘样本只取最近的异类保留样本。没有可选异类时，分子分母都跳过。
    different = ~matched.T
    nearest = (zf @ zr.T).masked_fill(~different, -1e9).max(dim=1).values
    valid = different.any(dim=1)
    confusion = -F.logsigmoid(0.1 * (nearest - m_confuse))
    confuse = confusion.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    return retain + confuse


def train_tms(model, loader, text, cfg, device, *, threshold=None):
    if threshold is None:
        threshold = fisher_threshold(cfg)
    with fisher_views(loader) as (forget, retain):
        mask = fisher_mask(model, forget, retain, text, threshold, device)

    params = dict(model.named_parameters())
    masks = [(params[name], selected) for name, selected in mask.items()]
    optimizer = torch.optim.AdamW(
        [p for p, selected in masks if selected.any()], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    n_r = len(loader.batch_sampler.retain.sampler)
    n_f = len(loader.batch_sampler.forget.sampler)
    alpha_r, alpha_f = n_r / (n_r + n_f), n_f / (n_r + n_f)

    # 同一次前向拿到两种表示。类别 CE 使用投影后特征，TMS 使用投影前的 CLS。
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

        # 排除锚点自身。批内缺少同类邻居时，中心向量保持为零。
        same = yr[:, None] == yr[None, :]
        same.fill_diagonal_(False)
        count = same.float().sum(dim=1, keepdim=True).clamp(min=1)
        positive_sum = (zr[None, :, :] * same.float()[:, :, None]).sum(dim=1)
        positive_mean = F.normalize(positive_sum / count, dim=-1)
        preference = tms_loss(zr, positive_mean, zf, yr, yf, m_confuse=cfg.m_confuse)
        return {
            "L_retain": retain_ce,
            "L_forget": forget_ce,
            "L_tms": preference,
            "L_total": retain_ce - forget_ce + cfg.lambda_pref * preference,
        }

    with model.visual.ln_post.register_forward_hook(capture):
        history = train_epochs(model, loader, cfg, device, optimizer, objective, masks=masks)
    return history, alpha_r, alpha_f
