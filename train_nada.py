"""
StyleGAN-NADA training loop.

Usage:
    python train_nada.py \
        --ckpt /path/to/stylegan2-ffhq-config-f.pt \
        --source_text "Photo" \
        --target_text "Anime style photo" \
        --iters 300 \
        --out_dir checkpoints/anime

Assumes you already have a working StyleGAN2 Generator class + pretrained
checkpoint from stage 2 of your project. Import path below (`from model import
Generator`) should point to whatever module you used to load it there.
"""
import argparse
import os
import torch
import torchvision.utils as vutils

from clip_loss import CLIPWrapper, GlobalCLIPLoss, DirectionalCLIPLoss
from layer_freezing import (
    freeze_all,
    unfreeze_layers,
    select_layers_to_train,
    get_n_latent,
    mapping,
    forward_from_wplus,
)

# TODO: point this at your own StyleGAN2 Generator implementation (stage 2)
from model import Generator  # e.g. rosinality/stylegan2-pytorch style Generator


def load_generator(ckpt_path, device, size=1024, latent_dim=512, n_mlp=8):
    g = Generator(size, latent_dim, n_mlp).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    g.load_state_dict(ckpt["g_ema"] if "g_ema" in ckpt else ckpt)
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--source_text", type=str, default="Photo")
    parser.add_argument("--target_text", type=str, required=True)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--k_layers", type=int, default=None)
    parser.add_argument("--select_every", type=int, default=1,
                         help="how often to re-run layer selection (1 = every iter, as in the paper)")
    parser.add_argument("--out_dir", type=str, default="checkpoints/run")
    parser.add_argument("--sample_every", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    G_frozen = load_generator(args.ckpt, device)
    G_train = load_generator(args.ckpt, device)
    freeze_all(G_frozen)
    G_train.train()

    clip_wrapper = CLIPWrapper(device)
    global_loss_fn = GlobalCLIPLoss(clip_wrapper, args.target_text)
    directional_loss_fn = DirectionalCLIPLoss(clip_wrapper, args.source_text, args.target_text)

    optimizer = torch.optim.Adam(G_train.parameters(), lr=args.lr, betas=(0.9, 0.99))

    fixed_z = torch.randn(4, 512, device=device)  # for qualitative monitoring

    current_layers = None
    for it in range(1, args.iters + 1):
        if current_layers is None or it % args.select_every == 0:
            current_layers = select_layers_to_train(
                G_train, global_loss_fn, device,
                batch_size=args.batch_size, k_layers=args.k_layers,
            )
            freeze_all(G_train)
            unfreeze_layers(G_train, current_layers)
            # Rebuild optimizer so it only tracks currently-trainable params
            optimizer = torch.optim.Adam(
                [p for p in G_train.parameters() if p.requires_grad],
                lr=args.lr, betas=(0.9, 0.99),
            )

        z = torch.randn(args.batch_size, 512, device=device)
        with torch.no_grad():
            w = mapping(G_train, z)
            n_latent = get_n_latent(G_train)
            w_plus = w.unsqueeze(1).repeat(1, n_latent, 1)
            img_source = forward_from_wplus(G_frozen, w_plus).detach()

        img_target = forward_from_wplus(G_train, w_plus)

        loss = directional_loss_fn(img_source, img_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % 10 == 0:
            print(f"[{it}/{args.iters}] directional CLIP loss = {loss.item():.4f} "
                  f"| trained layers = {sorted(current_layers)}")

        if it % args.sample_every == 0 or it == args.iters:
            with torch.no_grad():
                w_fixed = mapping(G_train, fixed_z)
                w_fixed_plus = w_fixed.unsqueeze(1).repeat(1, get_n_latent(G_train), 1)
                sample = forward_from_wplus(G_train, w_fixed_plus)
                vutils.save_image(
                    sample, os.path.join(args.out_dir, f"sample_{it:04d}.png"),
                    normalize=True, value_range=(-1, 1),
                )
            torch.save(G_train.state_dict(), os.path.join(args.out_dir, "g_train_latest.pt"))

    print(f"Done. Final checkpoint at {os.path.join(args.out_dir, 'g_train_latest.pt')}")


if __name__ == "__main__":
    main()
