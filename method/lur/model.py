"""LUR visual encoder with frozen normalized CLIP text features."""

import torch
import torch.nn.functional as F
from torch import nn


class VisualLUR(nn.Module):
    """Train CLIP's entire visual tower using cosine logits for both cross-entropies."""

    def __init__(self, visual, text):
        super().__init__()
        self.visual = visual.requires_grad_(True)
        self.register_buffer("text", text.detach())

    def forward(self, images):
        # 文本向量已归一化并冻结，两侧交叉熵都直接使用余弦相似度。
        image = F.normalize(self.visual(images), dim=-1)
        return image @ self.text.T


@torch.no_grad()
def load_clip(weights, classnames, device):
    import open_clip

    # Read the OpenAI archive directly, avoiding a second in-memory file buffer.
    clip = open_clip.load_openai_model(str(weights), device=device, precision="fp32")
    clip.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16-quickgelu")
    tokens = tokenizer([f"a photo of {label}" for label in classnames])
    text = F.normalize(clip.encode_text(tokens.to(device)), dim=-1)
    return VisualLUR(clip.visual, text)
