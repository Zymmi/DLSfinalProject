"""
Minimal Gradio demo: sample from the adapted generator on demand.
Run: python app.py --ckpt checkpoints/anime/g_train_latest.pt
"""
import argparse
import torch
import gradio as gr
import numpy as np

from layer_freezing import get_n_latent, mapping, forward_from_wplus
from model import Generator  # TODO: same import as train_nada.py

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, required=True)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
G = Generator(1024, 512, 8).to(device)
G.load_state_dict(torch.load(args.ckpt, map_location=device))
G.eval()


@torch.no_grad()
def generate(seed):
    torch.manual_seed(int(seed))
    z = torch.randn(1, 512, device=device)
    w = mapping(G, z)
    w_plus = w.unsqueeze(1).repeat(1, get_n_latent(G), 1)
    img = forward_from_wplus(G, w_plus)[0]
    img = ((img.clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 0).cpu().numpy()
    return img


demo = gr.Interface(
    fn=generate,
    inputs=gr.Number(value=0, label="Seed"),
    outputs=gr.Image(type="numpy", label="Generated face"),
    title="StyleGAN-NADA domain-adapted face generator",
)

if __name__ == "__main__":
    demo.launch()
