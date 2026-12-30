"""OVDU uses unscaled cosine similarity to fixed CLIP text embeddings."""

import open_clip
import torch
import torch.nn.functional as F

from method.ovdu import BASE_MODEL


def load_clip(weights, classnames, device, model_name=BASE_MODEL):
    model = open_clip.create_model(model_name, pretrained=str(weights), weights_only=False)
    model.to(device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(model_name)([f"a photo of {name}" for name in classnames])
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(device)), dim=-1)

    # Fisher 与训练的 CE 都用原始余弦相似度，评测沿用同一分类器。
    def logits(images):
        return F.normalize(model.encode_image(images), dim=-1) @ text.T

    return model, text, logits
