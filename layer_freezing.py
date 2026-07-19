"""
Adaptive layer-freezing (StyleGAN-NADA, Sec 4.3).

At every training iteration:
  1. Freeze the whole G_train.
  2. Sample w, replicate to W+ (one latent vector per style layer).
  3. Run a few steps of StyleCLIP-style *latent* optimization (global CLIP loss)
     against the target text, generator weights held fixed.
  4. Measure how much each per-layer latent moved -> that tells us which layers
     are most relevant to the requested domain shift right now.
  5. Unfreeze only the top-k such layers for this iteration's weight update.

This module is written against rosinality's stylegan2-pytorch Generator API
(the one most DLS/most public StyleGAN2 PyTorch ports are based on), where:
  - generator.n_latent            -> number of style layers (W+ dimension)
  - generator.style(z)            -> mapping network, z -> w
  - generator([w], input_is_latent=True) -> image (w can be a list of per-layer
    latents by passing input_is_latent=True and shape (B, n_latent, D) directly
    to the low-level forward if your fork supports it; adjust `forward_from_wplus`
    below to match your exact fork if it differs)

If your Generator class differs, you only need to change:
  - `get_n_latent`, `mapping`, `forward_from_wplus` below.
Everything else (the selection logic) is generator-agnostic.
"""
from typing import List
import torch
import torch.nn as nn


def get_n_latent(generator) -> int:
    return generator.n_latent  # TODO: adapt if your fork names this differently


def mapping(generator, z: torch.Tensor) -> torch.Tensor:
    """z -> w (single vector, to be replicated into W+)."""
    return generator.style(z)  # TODO: adapt to your mapping-network call


def forward_from_wplus(generator, w_plus: torch.Tensor):
    """
    w_plus: (B, n_latent, D) already-replicated per-layer latents.
    Returns generated images (B, 3, H, W).
    """
    # rosinality-style forward accepts a list of latents + input_is_latent=True;
    # passing the already-broadcast W+ tensor directly works because it treats
    # dim=1 as the per-layer index when noise/truncation are disabled.
    img, _ = generator([w_plus], input_is_latent=True, input_is_wplus=True)
    return img
    # TODO: if your fork doesn't support `input_is_wplus`, replace with the
    # equivalent call your codebase exposes for per-layer style injection.


def get_style_layer_modules(generator) -> List[nn.Module]:
    """
    Returns the list of modules that each consume ONE style vector, in the same
    order as the n_latent dimension of W+. For rosinality's Generator this is:
    [conv1, to_rgb1, *convs, *to_rgbs] roughly interleaved - adapt to your fork's
    actual module list order if freezing granularity needs to match exactly.
    """
    modules = [generator.conv1, generator.to_rgb1]
    modules += list(generator.convs)
    modules += list(generator.to_rgbs)
    return modules  # TODO: verify this order matches your generator's n_latent indexing


def freeze_all(generator):
    for p in generator.parameters():
        p.requires_grad_(False)


def unfreeze_layers(generator, layer_indices: List[int]):
    modules = get_style_layer_modules(generator)
    for idx in layer_indices:
        if idx < len(modules):
            for p in modules[idx].parameters():
                p.requires_grad_(True)


def select_layers_to_train(
    generator,
    global_clip_loss_fn,
    device,
    batch_size: int = 4,
    n_latent_opt_steps: int = 30,
    lr: float = 0.05,
    k_layers: int = None,
):
    """
    Implements steps 1-5 above. Returns a list of layer indices to unfreeze
    for THIS iteration's weight update. Generator weights are left frozen on
    return; caller should call unfreeze_layers() with the result.
    """
    freeze_all(generator)
    n_latent = get_n_latent(generator)
    z = torch.randn(batch_size, 512, device=device)
    with torch.no_grad():
        w = mapping(generator, z)  # (B, D)
    w_plus_init = w.unsqueeze(1).repeat(1, n_latent, 1).detach()
    w_plus = w_plus_init.clone().requires_grad_(True)

    opt = torch.optim.Adam([w_plus], lr=lr)
    for _ in range(n_latent_opt_steps):
        opt.zero_grad()
        img = forward_from_wplus(generator, w_plus)
        loss = global_clip_loss_fn(img)
        loss.backward()
        opt.step()

    # Per-layer displacement, averaged over batch and latent dim
    delta = (w_plus.detach() - w_plus_init).norm(dim=-1).mean(dim=0)  # (n_latent,)

    if k_layers is None:
        k_layers = max(1, int(0.5 * n_latent))  # default: half the layers

    top_k = torch.topk(delta, k=min(k_layers, n_latent)).indices.tolist()
    return top_k
