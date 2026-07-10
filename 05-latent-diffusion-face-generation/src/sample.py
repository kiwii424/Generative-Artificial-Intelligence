"""Sampling: generate images from a trained (EMA) UNet checkpoint.

Gotchas handled here:
- initial latents MUST be scaled by scheduler.init_noise_sigma
- clip_sample=False / thresholding=False everywhere (latents are unbounded)
- set_timesteps() is called per batch (DPMSolver keeps internal state across steps)
- decode: latents / 0.18215 -> vae.decode -> clamp(-1,1) -> [0,1]
- output names strictly 0000.png ... 2999.png

Usage:
  python sample.py --checkpoint_dir outputs/run1/checkpoints/best_ema \
      --output_dir ../results --scheduler dpm++ --steps 50 --num_samples 3000
  Multi-GPU sharding: --shard 0/4 ... --shard 3/4 (same seed; disjoint slices)
"""

import argparse
import os
from pathlib import Path

import torch
from diffusers import (AutoencoderKL, DDIMScheduler, DDPMScheduler,
                       DPMSolverMultistepScheduler, UNet2DModel)
from torchvision import transforms
from tqdm import tqdm

from model import VAE_SCALING_FACTOR

BETA_KWARGS = dict(
    num_train_timesteps=1000,
    beta_start=0.00085,
    beta_end=0.012,
    beta_schedule="scaled_linear",
)


def make_scheduler(name):
    """Sampling scheduler with EXACTLY the same beta schedule as training."""
    if name == "ddpm":
        return DDPMScheduler(**BETA_KWARGS, clip_sample=False)
    if name == "ddim":
        return DDIMScheduler(**BETA_KWARGS, clip_sample=False, set_alpha_to_one=False)
    if name == "dpm++":
        return DPMSolverMultistepScheduler(
            **BETA_KWARGS, algorithm_type="dpmsolver++", thresholding=False)
    raise ValueError(f"Unknown scheduler: {name}")


@torch.no_grad()
def generate_latents(unet, scheduler, num_inference_steps, num_samples,
                     batch_size, device, generator=None, progress=True):
    """Returns (num_samples, 4, 32, 32) latents in the SCALED space (training space)."""
    unet.eval()
    latent_shape = (unet.config.in_channels, unet.config.sample_size, unet.config.sample_size)
    out = []
    pbar = tqdm(total=num_samples, desc="Sampling", disable=not progress, ncols=0)
    done = 0
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        # CPU generator for device-independent reproducibility
        latents = torch.randn((bs, *latent_shape), generator=generator)
        latents = latents.to(device) * scheduler.init_noise_sigma
        scheduler.set_timesteps(num_inference_steps, device=device)  # also resets solver state
        for t in scheduler.timesteps:
            model_input = scheduler.scale_model_input(latents, t)
            noise_pred = unet(model_input, t).sample
            latents = scheduler.step(noise_pred, t, latents).prev_sample
        out.append(latents.cpu())
        done += bs
        pbar.update(bs)
    pbar.close()
    return torch.cat(out)


@torch.no_grad()
def decode_latents(vae, latents, batch_size=16, device=None):
    """Scaled latents -> images in [0,1], (N,3,256,256), on CPU."""
    device = device or next(vae.parameters()).device
    images = []
    for i in range(0, latents.shape[0], batch_size):
        lat = latents[i:i + batch_size].to(device) / VAE_SCALING_FACTOR
        img = vae.decode(lat, return_dict=False)[0]
        img = ((img.clamp(-1, 1) + 1) / 2).cpu()
        images.append(img)
    return torch.cat(images)


def save_images(images, output_dir, start_idx=0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    to_pil = transforms.ToPILImage()
    for i in range(images.shape[0]):
        to_pil(images[i]).save(output_dir / f"{start_idx + i:04d}.png")


def main():
    parser = argparse.ArgumentParser(description="Generate samples from a trained UNet (use the EMA checkpoint!)")
    parser.add_argument("--checkpoint_dir", required=True, help="UNet folder saved with save_pretrained (EMA)")
    parser.add_argument("--output_dir", default="../results")
    parser.add_argument("--scheduler", default="dpm++", choices=["ddpm", "ddim", "dpm++"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num_samples", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--decode_batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", default=None, help="i/n: generate the i-th of n disjoint slices")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")

    # Shard: contiguous slice of the global index range; per-shard seed offset
    start, end = 0, args.num_samples
    seed = args.seed
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        per = (args.num_samples + n - 1) // n
        start, end = i * per, min((i + 1) * per, args.num_samples)
        seed = args.seed + 1000 * i
        print(f"Shard {i}/{n}: generating indices [{start}, {end})")

    unet = UNet2DModel.from_pretrained(args.checkpoint_dir).to(device)
    unet.requires_grad_(False)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.requires_grad_(False)
    scheduler = make_scheduler(args.scheduler)
    generator = torch.Generator().manual_seed(seed)

    latents = generate_latents(unet, scheduler, args.steps, end - start,
                               args.batch_size, device, generator)
    images = decode_latents(vae, latents, args.decode_batch_size, device)
    save_images(images, args.output_dir, start_idx=start)
    print(f"Saved {images.shape[0]} images to {args.output_dir} "
          f"({args.scheduler}, {args.steps} steps, seed {seed})")


if __name__ == "__main__":
    main()
