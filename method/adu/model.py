"""ADU's visual-only prompt design for the OpenAI ViT-B/16 checkpoint."""

from collections import OrderedDict

import torch
import torch.nn.functional as F
from open_clip import tokenize
from open_clip.model import convert_weights_to_lp
from open_clip.transformer import LayerNormFp32, QuickGELU, ResidualAttentionBlock, TextTransformer
from torch import nn

from officehome import DOMAINS

PROMPT_LENGTH = 8
PROMPT_DEPTH = 9


def _prompt(width):
    return nn.Parameter(torch.empty(PROMPT_LENGTH, width).normal_(std=0.02))


class InstaPG(nn.Module):
    """Generate the ninth layer's prompts by attending to the image's patch tokens."""

    def __init__(self, width, heads):
        super().__init__()
        self.pre_norm1 = nn.LayerNorm(width)
        self.pre_norm2 = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads)
        self.post_norm = nn.LayerNorm(width)
        # Use the original ffn.net keys so saved ADU state dicts still load strictly.
        self.ffn = nn.Sequential(
            OrderedDict(
                net=nn.Sequential(
                    nn.Linear(width, 4 * width), QuickGELU(), nn.Linear(4 * width, width)
                )
            )
        )

    def forward(self, prompts, patches):
        q = self.pre_norm1(prompts)
        kv = self.pre_norm2(patches)
        attended, _ = self.cross_attention(q, kv, kv)
        context = self.post_norm(attended + q)
        return self.ffn(context.transpose(0, 1)).transpose(0, 1) + context


class PromptBlock(ResidualAttentionBlock):
    def __init__(self, width, heads, index):
        super().__init__(
            width, heads, act_layer=QuickGELU, norm_layer=LayerNormFp32, batch_first=False
        )
        # Layer one receives the prompts from the image embedding, before ln_pre.
        if 0 < index < PROMPT_DEPTH:
            self.VPT_shallow = _prompt(width)
        if index == PROMPT_DEPTH - 1:
            self.cross_attn = InstaPG(width, heads)

    def forward(self, x):
        if hasattr(self, "VPT_shallow"):
            tokens = x[:-PROMPT_LENGTH]
            prompt = self.VPT_shallow.expand(x.size(1), -1, -1).transpose(0, 1).to(x.dtype)
            if hasattr(self, "cross_attn"):
                prompt = self.cross_attn(prompt, tokens[1:])
            x = torch.cat((tokens, prompt), dim=0)
        return super().forward(x)


class PromptedViT(nn.Module):
    def __init__(self, width=768, layers=12, patch_size=16, grid_size=14, output_dim=512):
        super().__init__()
        # Interleave CLIP blocks and prompts in their original initialization order.
        self.conv1 = nn.Conv2d(3, width, patch_size, stride=patch_size, bias=False)
        self.VPT = _prompt(width)
        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(grid_size**2 + 1, width))
        self.ln_pre = LayerNormFp32(width)
        blocks = nn.Sequential(*(PromptBlock(width, width // 64, i) for i in range(layers)))
        self.transformer = nn.Sequential(OrderedDict(resblocks=blocks))
        self.ln_post = LayerNormFp32(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, images):
        patches = self.conv1(images).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(patches.dtype).expand(len(images), 1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.positional_embedding.to(patches.dtype)
        prompts = self.VPT.expand(len(images), -1, -1).to(patches.dtype)
        x = self.ln_pre(torch.cat((tokens, prompts), dim=1))
        x = self.transformer(x.transpose(0, 1)).transpose(0, 1)
        return self.ln_post(x[:, 0]) @ self.proj, self.ln_post(x[:, 1:]) @ self.proj


class ADUClip(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.visual = PromptedViT()
        self.encode_text = TextTransformer(act_layer=QuickGELU, norm_layer=LayerNormFp32)
        # Match the sequence-first attention layout of the original FP16 encoder.
        self.encode_text.transformer.batch_first = False
        for block in self.encode_text.transformer.resblocks:
            block.attn.batch_first = False
        self.register_buffer("logit_scale", state["logit_scale"].float())
        convert_weights_to_lp(self)
        self.visual.proj = nn.Parameter(self.visual.proj.half(), requires_grad=False)
        # InstaPG also runs its layer norms in FP16, unlike CLIP's layer norms.
        self.visual.transformer.resblocks[PROMPT_DEPTH - 1].cross_attn.half()
        self.encode_text.load_state_dict({key: state[key] for key in self.encode_text.state_dict()})
        visual = {k.removeprefix("visual."): v for k, v in state.items() if k.startswith("visual.")}
        missing, extra = self.visual.load_state_dict(visual, strict=False)
        if extra or any("VPT" not in k and "cross_attn" not in k for k in missing):
            raise ValueError(f"Incompatible ViT-B/16 weights: missing={missing}, extra={extra}")


def load_clip_to_cpu(weights):
    try:
        state = torch.jit.load(str(weights), map_location="cpu").eval().state_dict()
    except RuntimeError:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    return ADUClip(state).eval()


class VisualADU(nn.Module):
    def __init__(self, backbone, classnames):
        super().__init__()
        backbone.requires_grad_(False)
        tokens = tokenize([f"a photo of a {name}" for name in classnames])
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
