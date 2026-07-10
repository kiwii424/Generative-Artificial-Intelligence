"""Generate a large pool of EDM samples -> save latents (fp16) + 8-bit Inception
features, WITHOUT saving 30k+ PNGs. Selected indices are decoded later.

Usage:
  python pool.py --checkpoint_dir ../outputs/p2_edm/checkpoints/best_ema \
      --num 50000 --sampler heun --steps 50 --out_dir ../pool_v1 [sampler/guidance flags]
Outputs: <out_dir>/latents.pt (N,4,32,32 fp16), <out_dir>/feats.npy (N,2048),
         <out_dir>/meta.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_p = Path(__file__).resolve()
PROJECT_ROOT = _p.parents[2] if _p.parents[1].name == "code" else _p.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # this module dir (code/src)
from edm import (SIGMA_MAX, SIGMA_MIN, apply_moment_match, heun_sample_fn,  # noqa: E402
                 make_denoise, real_latent_moments, stochastic_sample)
from eval_fid import FIDEvaluator  # noqa: E402
from sample import decode_latents  # noqa: E402


def quantize8(img):
    return (img.clamp(0, 1) * 255).round() / 255.0


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num", type=int, default=50000)
    p.add_argument("--gen_batch", type=int, default=256, help="latents per sampling batch")
    p.add_argument("--decode_batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--sigma_data", type=float, default=None)
    p.add_argument("--sampler", default="heun", choices=["heun", "stochastic"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--sigma_min", type=float, default=None)
    p.add_argument("--sigma_max", type=float, default=None)
    p.add_argument("--s_churn", type=float, default=0.0)
    p.add_argument("--s_min", type=float, default=0.0)
    p.add_argument("--s_max", type=float, default=float("inf"))
    p.add_argument("--s_noise", type=float, default=1.0)
    p.add_argument("--d_bad", default=None)
    p.add_argument("--guidance_w", type=float, default=0.0)
    p.add_argument("--moment_match", action="store_true")
    p.add_argument("--cache_path", default=str(PROJECT_ROOT / "outputs" / "latent_cache.pt"))
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    from diffusers import UNet2DModel, AutoencoderKL
    unet = UNet2DModel.from_pretrained(args.checkpoint_dir).to(device); unet.requires_grad_(False)
    meta = json.loads((Path(args.checkpoint_dir) / "fid.json").read_text())
    sigma_data = args.sigma_data or meta["sigma_data"]
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device); vae.requires_grad_(False)
    ev = FIDEvaluator(device=device)

    unet_bad = None
    if args.d_bad and args.guidance_w != 0.0:
        unet_bad = UNet2DModel.from_pretrained(args.d_bad).to(device); unet_bad.requires_grad_(False)
    denoise_fn = make_denoise(unet, sigma_data, unet_bad, args.guidance_w)
    smin = args.sigma_min or SIGMA_MIN; smax = args.sigma_max or SIGMA_MAX
    rm = rs = None
    if args.moment_match:
        rm, rs = real_latent_moments(args.cache_path)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    all_lat, all_feat = [], []
    done = 0
    gen = torch.Generator().manual_seed(args.seed)
    while done < args.num:
        bs = min(args.gen_batch, args.num - done)
        if args.sampler == "stochastic":
            lat = stochastic_sample(denoise_fn, sigma_data, args.steps, bs, bs, device, generator=gen,
                                    sigma_max=smax, sigma_min=smin, s_churn=args.s_churn,
                                    s_min=args.s_min, s_max=args.s_max, s_noise=args.s_noise, progress=False)
        else:
            lat = heun_sample_fn(denoise_fn, args.steps, bs, bs, device, generator=gen,
                                 sigma_max=smax, sigma_min=smin, progress=False)
        if args.moment_match:
            gm = lat.mean(dim=(0, 2, 3)); gs = lat.std(dim=(0, 2, 3))
            lat = apply_moment_match(lat, gm, gs, rm, rs)
        imgs = decode_latents(vae, lat, batch_size=args.decode_batch, device=device)  # [0,1] CPU
        imgs = quantize8(imgs)                                                         # 8-bit round-trip
        feat = ev.features_from_tensor(imgs)
        all_lat.append(lat.half()); all_feat.append(feat)
        done += bs
        print(f"  pool {done}/{args.num}", flush=True)

    latents = torch.cat(all_lat); feats = np.concatenate(all_feat)
    torch.save(latents, out_dir / "latents.pt")
    np.save(out_dir / "feats.npy", feats)
    (out_dir / "meta.json").write_text(json.dumps({**vars(args), "sigma_data": sigma_data, "n": int(done)}, indent=2))
    print(f"saved pool: {latents.shape} latents, {feats.shape} feats -> {out_dir}")
    print(f"pool FID (all {done}) = {ev.fid_from_features(feats):.4f}")


if __name__ == "__main__":
    main()
