"""Decode selected pool latents -> 256x256 PNG (E3 step c).

moment_match was already applied to pool latents.pt during generation, so do NOT
re-apply here. 8-bit PNG save matches the features used for selection.

Usage:
  python decode_sel.py --latents ../pool_v1/latents.pt --idx ../pool_v1/sel.npy \
      --out_dir ../sub_v3 --batch_size 64
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

import sys
_p = Path(__file__).resolve()
PROJECT_ROOT = _p.parents[2] if _p.parents[1].name == "code" else _p.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # this module dir (code/src)
from model import VAE_SCALING_FACTOR  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latents", required=True)
    p.add_argument("--idx", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device); vae.requires_grad_(False)

    latents = torch.load(args.latents, map_location="cpu", weights_only=True)  # (N,4,32,32) fp16, scaled
    idx = np.load(args.idx)
    sel = latents[idx].float()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    to_pil = transforms.ToPILImage()
    n = 0
    for i in range(0, len(sel), args.batch_size):
        lat = sel[i:i + args.batch_size].to(device) / VAE_SCALING_FACTOR
        img = vae.decode(lat, return_dict=False)[0]
        img = ((img.clamp(-1, 1) + 1) / 2).cpu()
        img = (img * 255).round() / 255.0          # 8-bit round-trip (matches selection feats)
        for j in range(img.shape[0]):
            to_pil(img[j]).save(out / f"{n:04d}.png")
            n += 1
    print(f"decoded {n} selected images -> {out}")


if __name__ == "__main__":
    main()
