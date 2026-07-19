"""
CLIP-guidance losses for StyleGAN-NADA.

Implements:
  - GlobalCLIPLoss: 1 - cos(CLIP(image), CLIP(text))   [StyleCLIP-style, used ONLY
    inside the adaptive layer-freezing latent-optimization step, not for the
    final generator update]
  - DirectionalCLIPLoss: aligns the CLIP-space direction between the two
    generators' outputs with the CLIP-space direction between the two text
    prompts (StyleGAN-NADA, Sec 4.2).

Both losses assume images are in [-1, 1] (typical StyleGAN2 output range) and
internally resize/normalize for CLIP's expected input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip


CLIP_INPUT_SIZE = 224
# Standard CLIP normalization constants
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class CLIPWrapper(nn.Module):
    """Loads CLIP once and exposes image/text encoders with the right preprocessing."""

    def __init__(self, device, clip_model="ViT-B/32"):
        super().__init__()
        self.device = device
        self.model, _ = clip.load(clip_model, device=device, jit=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.mean = CLIP_MEAN.to(device)
        self.std = CLIP_STD.to(device)

    def preprocess_images(self, images):
        # images: (B, 3, H, W) in [-1, 1] -> CLIP expects [0, 1] normalized
        images = (images + 1) / 2
        images = F.interpolate(
            images, size=(CLIP_INPUT_SIZE, CLIP_INPUT_SIZE), mode="bicubic", align_corners=False
        )
        images = (images - self.mean) / self.std
        return images

    def encode_images(self, images):
        images = self.preprocess_images(images)
        feats = self.model.encode_image(images)
        return feats / feats.norm(dim=-1, keepdim=True)

    def encode_text(self, text_list):
        tokens = clip.tokenize(text_list).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
        return feats / feats.norm(dim=-1, keepdim=True)


class GlobalCLIPLoss(nn.Module):
    """1 - cos(CLIP_image, CLIP_text). Used only for per-iteration layer selection."""

    def __init__(self, clip_wrapper: CLIPWrapper, target_text: str):
        super().__init__()
        self.clip = clip_wrapper
        self.target_embed = self.clip.encode_text([target_text])  # (1, D)

    def forward(self, images):
        img_embed = self.clip.encode_images(images)
        sim = (img_embed * self.target_embed).sum(dim=-1)
        return (1 - sim).mean()


class DirectionalCLIPLoss(nn.Module):
    """
    L = 1 - cos(delta_I, delta_T)
    delta_T = CLIP_text(target) - CLIP_text(source)      [precomputed once]
    delta_I = CLIP_image(G_train(w)) - CLIP_image(G_frozen(w))   [per batch]
    """

    def __init__(self, clip_wrapper: CLIPWrapper, source_text: str, target_text: str):
        super().__init__()
        self.clip = clip_wrapper
        with torch.no_grad():
            source_embed = self.clip.encode_text([source_text])
            target_embed = self.clip.encode_text([target_text])
            delta_t = target_embed - source_embed
            self.delta_t = delta_t / delta_t.norm(dim=-1, keepdim=True)

    def forward(self, img_source, img_target):
        # img_source should come from G_frozen (no grad needed on it, but we don't
        # need to detach here since it's only used to build the direction; do
        # detach at the call site to save memory/compute).
        embed_source = self.clip.encode_images(img_source)
        embed_target = self.clip.encode_images(img_target)
        delta_i = embed_target - embed_source
        delta_i = delta_i / delta_i.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = (delta_i * self.delta_t).sum(dim=-1)
        return (1 - sim).mean()
