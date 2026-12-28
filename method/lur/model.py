"""LUR visual encoder with frozen CLIP text features and temperature."""

import torch
import torch.nn.functional as F
from torch import nn


class VisualLUR(nn.Module):
    """Train CLIP's entire visual tower against fixed text features and temperature."""

    def __init__(self, visual, text, scale):
        super().__init__()
        self.visual = visual.requires_grad_(True)
        self.register_buffer("text", text.detach())
        self.register_buffer("scale", scale.detach())

    def forward(self, images):
        image = F.normalize(self.visual(images), dim=-1)
        return self.scale * image @ self.text.T


@torch.no_grad()
def load_clip(weights, classnames, device):
    import open_clip

    # Read the verified OpenAI archive directly, avoiding a second in-memory file buffer.
    clip = open_clip.load_openai_model(str(weights), device=device, precision="fp32")
    clip.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16-quickgelu")
    tokens = tokenizer([f"a photo of {label}" for label in classnames])
    text = F.normalize(clip.encode_text(tokens.to(device)), dim=-1)
    return VisualLUR(clip.visual, text, clip.logit_scale.exp())
