"""Data pipeline.

Two modes:
1. LatentDataset (default, fast): pre-encode all images + their horizontal flips
   through the frozen VAE ONCE (cache_latents()), storing posterior mean/std in fp16.
   At train time: latent = (mean + std * randn) * 0.18215, resampled every step.
   Semantically equivalent to online VAE encoding with RandomHorizontalFlip(0.5):
   the flip happens in PIXEL space before encoding (flipping latents is NOT equivalent),
   and the posterior is resampled fresh each draw.
2. ImageDataset (--online_vae fallback): classic pixel pipeline, VAE encode per step.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

from model import VAE_SCALING_FACTOR

_p = Path(__file__).resolve()
PROJECT_ROOT = _p.parents[2] if _p.parents[1].name == "code" else _p.parents[1]
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "public_data" / "images"
DEFAULT_CACHE_PATH = PROJECT_ROOT / "outputs" / "latent_cache.pt"


class ImageDataset(Dataset):
    """Pixel-space dataset with horizontal flip augmentation (for --online_vae mode)."""

    def __init__(self, image_dir, image_size=256, hflip=True):
        self.image_paths = sorted(p for p in Path(image_dir).glob("*.png") if p.is_file())
        ops = [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ]
        if hflip:
            ops.append(transforms.RandomHorizontalFlip(0.5))
        ops += [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
        self.transform = transforms.Compose(ops)
        print(f"Found {len(self.image_paths)} images in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(image)


class LatentDataset(Dataset):
    """Cached VAE posterior dataset. Each item: scaled latent (4,32,32) fp32,
    posterior freshly resampled. Contains original + hflipped versions."""

    def __init__(self, cache_path=DEFAULT_CACHE_PATH):
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        self.mean = cache["mean"]    # (N,4,32,32) fp16
        self.std = cache["std"]      # (N,4,32,32) fp16
        self.scaling_factor = cache["scaling_factor"]
        print(f"Loaded latent cache: {self.mean.shape[0]} entries from {cache_path}")

    def __len__(self):
        return self.mean.shape[0]

    def __getitem__(self, idx):
        mean = self.mean[idx].float()
        std = self.std[idx].float()
        latent = mean + std * torch.randn_like(mean)
        return latent * self.scaling_factor


@torch.no_grad()
def cache_latents(image_dir=DEFAULT_IMAGE_DIR, cache_path=DEFAULT_CACHE_PATH,
                  batch_size=16, device=None, limit=None):
    """Encode every image (and its pixel-space hflip) once; store posterior mean/std fp16."""
    from diffusers import AutoencoderKL

    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.requires_grad_(False)
    vae.eval()

    dataset = ImageDataset(image_dir, hflip=False)
    paths = dataset.image_paths if limit is None else dataset.image_paths[:limit]

    means, stds = [], []
    for i in tqdm(range(0, len(paths), batch_size), desc="Encoding latents"):
        batch = torch.stack([dataset.transform(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]])
        batch = batch.to(device)
        for px in (batch, torch.flip(batch, dims=[3])):  # original + hflip (pixel space)
            dist = vae.encode(px).latent_dist
            means.append(dist.mean.cpu().half())
            stds.append(dist.std.cpu().half())

    cache = {
        "mean": torch.cat(means),
        "std": torch.cat(stds),
        "scaling_factor": VAE_SCALING_FACTOR,
    }
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"Saved {cache['mean'].shape[0]} latent posteriors ({len(paths)} images x2 flips) to {cache_path}")
    # Report std of scaled latents - this is sigma_data for EDM (expect ~1.0)
    sample = cache["mean"][:512].float() * VAE_SCALING_FACTOR
    print(f"std of scaled latent means (~sigma_data, expect ~1.0): {sample.std().item():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-encode VAE latent cache")
    parser.add_argument("--image_dir", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Encode only first N images (smoke test)")
    args = parser.parse_args()
    cache_latents(args.image_dir, args.cache_path, args.batch_size, limit=args.limit)
