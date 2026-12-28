"""OVDU uses unscaled cosine similarity to fixed CLIP text embeddings."""

import open_clip
import torch
import torch.nn.functional as F

MODEL = "ViT-B-16-quickgelu"


def load_clip(weights, classnames, device):
    model = open_clip.create_model(MODEL, pretrained=str(weights), weights_only=False)
    model.to(device).eval().requires_grad_(False)
    model.visual.requires_grad_(True)
    tokens = open_clip.get_tokenizer(MODEL)([f"a photo of {name}" for name in classnames])
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens.to(device)), dim=-1)

    def logits(images):
        return F.normalize(model.encode_image(images), dim=-1) @ text.T

    return model, text, logits
