# DLSfinalProject
Наверное каждому человеку хотелось хотя бы раз превратить себя в шрека или бетмена. 
StyleCLIP и его старший брат StyleGAN-NADA как раз помогает решить этот вопрос!!!
(проект CLIP-Guided Domain Adaptation of Image Generators)
# StyleGAN-NADA project skeleton

Files:
- `clip_loss.py` — Global CLIP loss (layer-selection only) and Directional CLIP loss (the real training loss).
- `layer_freezing.py` — Adaptive layer-freezing scheme (Sec 4.3 of the paper).
- `train_nada.py` — Main training loop: two generators, directional loss, per-iteration layer selection.
- `validate.py` — CLIP score + FID-ready sample dumping.
- `app.py` — Gradio demo for the trained checkpoint.

## Before running anything: 3 adapter points

Everything above assumes rosinality-style `stylegan2-pytorch` (`from model import Generator`,
`generator([z], ...)`, `generator.style`, `generator.n_latent`, `generator.convs`, etc.),
since that's what most public StyleGAN2 PyTorch ports (and likely your stage-2 code) are
based on. Three things you MUST check/adjust to match your own stage-2 setup:

1. `model.py` import in `train_nada.py`, `validate.py`, `app.py` — point at wherever your
   Generator class lives.
2. `layer_freezing.get_n_latent` / `mapping` / `forward_from_wplus` — these three functions
   are the only place that talks to the generator's actual API. If your fork's `forward()`
   signature differs (e.g. it doesn't accept a pre-broadcast W+ tensor directly), you only
   need to rewrite `forward_from_wplus`; nothing else in `layer_freezing.py` needs to change.
3. `layer_freezing.get_style_layer_modules` — the module list order must match the order of
   `n_latent` indices your generator uses internally for per-layer style injection. Print
   `generator.n_latent` and cross-check against how many modules you're returning here — if
   your fork's convs/to_rgbs interleave differently, fix the list order.

## Running the stages

```bash
pip install -r requirements.txt

# Stage 4: train
python train_nada.py \
  --ckpt path/to/stylegan2-ffhq.pt \
  --source_text "Photo" \
  --target_text "Anime style photo" \
  --iters 300 \
  --out_dir checkpoints/anime

# Stage 5: validate (CLIP score + FID sample dump)
python validate.py \
  --ckpt checkpoints/anime/g_train_latest.pt \
  --target_text "Anime style photo" \
  --out_dir checkpoints/eval

# For real-image validation: run your GAN inversion (e4e/pSp or per-image latent
# optimization against G_frozen) to get w for a real photo, then call
# forward_from_wplus(G_train, w_plus) on that same w — see validate.py docstring.

# Stage 7 (optional): web demo
python app.py --ckpt checkpoints/anime/g_train_latest.pt
```

## Tuning notes if results look bad / you're short on time

- If images collapse to near-identical faces: you're likely still using the global
  loss for the actual weight update somewhere — double check only `directional_loss_fn`
  drives `optimizer.step()` in `train_nada.py`.
- If the domain shift is too weak: increase `--iters`, or increase `--k_layers` (more
  layers trainable per step), or try a stronger target prompt pair (e.g. source="Face",
  target="Anime drawing of a face" tends to work better than single-word prompts).
- If faces lose identity / structure badly: decrease `--k_layers`, lower `--lr`, or reduce
  `--select_every` frequency so fewer distinct layer-sets get updated over training.
- If it's too slow to iterate: cut `n_latent_opt_steps` in `select_layers_to_train`
  (30 → 10) and/or `--select_every` to e.g. 5 (re-select layers only every 5 iters
  instead of every iter) — this deviates slightly from the paper but is much faster
  and a reasonable thing to mention as a design trade-off in your report.
