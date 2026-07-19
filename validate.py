"""
Validation for StyleGAN-NADA runs.

Two things this script produces:
  1. CLIP score of the adapted generator's outputs vs the target text prompt
     (quantifies "did the domain shift succeed").
  2. A folder of generated images ready to be fed into an FID implementation
     (e.g. pytorch-fid / clean-fid) against a small real reference set of the
     target domain (e.g. a handful of anime face images you collect).

Real-image validation (GAN inversion) is stubbed out below: plug in your own
inversion method (e.g. e4e / pSp encoder, or per-image latent optimization
against G_frozen) to get w for a real photo, then feed that same w through
G_train exactly like in training.
"""
import argparse
import os
import torch
import torchvision.utils as vutils

from clip_loss import CLIPWrapper
from layer_freezing import get_n_latent, mapping, forward_from_wplus
from model import Generator  # TODO: same import as train_nada.py


def load_generator(ckpt_path, device, size=1024, latent_dim=512, n_mlp=8, state_dict_only=False):
    g = Generator(size, latent_dim, n_mlp).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if state_dict_only:
        g.load_state_dict(ckpt)
    else:
        g.load_state_dict(ckpt["g_ema"] if "g_ema" in ckpt else ckpt)
    g.eval()
    return g


@torch.no_grad()
def clip_score(generator, clip_wrapper, target_text, device, n_samples=64, batch_size=8):
    text_embed = clip_wrapper.encode_text([target_text])
    scores = []
    for i in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - i)
        z = torch.randn(bs, 512, device=device)
        w = mapping(generator, z)
        w_plus = w.unsqueeze(1).repeat(1, get_n_latent(generator), 1)
        img = forward_from_wplus(generator, w_plus)
        img_embed = clip_wrapper.encode_images(img)
        scores.append((img_embed * text_embed).sum(dim=-1))
    return torch.cat(scores).mean().item()


@torch.no_grad()
def dump_samples_for_fid(generator, out_dir, device, n_samples=200, batch_size=8):
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    while count < n_samples:
        bs = min(batch_size, n_samples - count)
        z = torch.randn(bs, 512, device=device)
        w = mapping(generator, z)
        w_plus = w.unsqueeze(1).repeat(1, get_n_latent(generator), 1)
        img = forward_from_wplus(generator, w_plus)
        for j in range(bs):
            vutils.save_image(
                img[j], os.path.join(out_dir, f"{count:05d}.png"),
                normalize=True, value_range=(-1, 1),
            )
            count += 1
    print(f"Saved {count} images to {out_dir}. Run e.g.:\n"
          f"  python -m pytorch_fid {out_dir} <real_reference_dir>")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="G_train checkpoint (.pt)")
    parser.add_argument("--target_text", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="checkpoints/eval")
    parser.add_argument("--n_clip_samples", type=int, default=64)
    parser.add_argument("--n_fid_samples", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = load_generator(args.ckpt, device, state_dict_only=True)
    clip_wrapper = CLIPWrapper(device)

    score = clip_score(generator, clip_wrapper, args.target_text, device, args.n_clip_samples)
    print(f"CLIP score vs '{args.target_text}': {score:.4f}  (higher = better domain match)")

    dump_samples_for_fid(generator, os.path.join(args.out_dir, "generated"), device, args.n_fid_samples)


if __name__ == "__main__":
    main()
