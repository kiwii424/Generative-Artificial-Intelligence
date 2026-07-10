"""FID evaluation harness - exact replica of the official scoring pipeline.

Replicates scoring_program/score.py's FID path (inception_v3 IMAGENET1K_V1,
transform_input=False, fc=Identity, Resize(299), Normalize(0.5)) without the
open_clip dependency, against the public ref stats (ref/test_mu.npy / test_sigma.npy).

Usage (CLI):
    python eval_fid.py --image_dir results/ [--num_images 3000] [--nn_check]
Usage (API, from train.py):
    evaluator = FIDEvaluator(ref_dir, device)
    fid = evaluator.fid_from_dir(image_dir)        # or
    fid = evaluator.fid_from_tensor(images)        # images in [0,1], (N,3,H,W)
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

_p = Path(__file__).resolve()
PROJECT_ROOT = _p.parents[2] if _p.parents[1].name == "code" else _p.parents[1]
DEFAULT_REF_DIR = PROJECT_ROOT / "ref"
DEFAULT_TRAIN_DIR = PROJECT_ROOT / "public_data" / "images"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FolderDataset(Dataset):
    """Mirrors the official FIDDataset: Resize(299) + Normalize(0.5)."""

    def __init__(self, image_paths, image_size=None):
        self.image_paths = image_paths
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            raise ValueError(
                f"Image {img_path} has size {img.size}, expected {self.image_size}x{self.image_size}"
            )
        return self.transform(img)


def get_inception_model():
    """Identical to the official get_inception_model()."""
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, transform_input=False)
    model.fc = nn.Identity()
    model.eval()
    return model


def calculate_fid(mu1, sigma1, mu2, sigma2):
    """Identical to the official calculate_fid()."""
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid


class FIDEvaluator:
    """Reusable evaluator: loads ref stats + inception once, evaluates many times."""

    def __init__(self, ref_dir=DEFAULT_REF_DIR, device=None, batch_size=64, num_workers=4):
        self.device = device if device is not None else get_device()
        self.batch_size = batch_size
        self.num_workers = num_workers
        ref_dir = Path(ref_dir)
        self.real_mu = np.load(ref_dir / "test_mu.npy")
        self.real_sigma = np.load(ref_dir / "test_sigma.npy")
        self.model = get_inception_model().to(self.device)
        # Normalization for tensors already in [0,1]
        self._tensor_norm = transforms.Normalize([0.5] * 3, [0.5] * 3)

    @torch.no_grad()
    def _features_from_loader(self, dataloader, verbose=False):
        feats = []
        from tqdm import tqdm
        for batch in tqdm(dataloader, desc="Inception features", disable=not verbose, ncols=0):
            batch = batch.to(self.device)
            feats.append(self.model(batch).cpu())
        return torch.cat(feats, dim=0).numpy()

    @torch.no_grad()
    def features_from_dir(self, image_dir, image_size=None, verbose=False):
        image_paths = sorted(glob.glob(os.path.join(str(image_dir), "**", "*.png"), recursive=True))
        if len(image_paths) == 0:
            raise ValueError(f"No PNG images found in {image_dir}")
        dataset = FolderDataset(image_paths, image_size)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers, pin_memory=(self.device.type == "cuda"))
        return self._features_from_loader(loader, verbose), image_paths

    @torch.no_grad()
    def features_from_tensor(self, images):
        """images: (N,3,H,W) float in [0,1] on any device."""
        feats = []
        for i in range(0, images.shape[0], self.batch_size):
            batch = images[i:i + self.batch_size].to(self.device, dtype=torch.float32)
            batch = torch.nn.functional.interpolate(
                batch, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
            batch = self._tensor_norm(batch)
            feats.append(self.model(batch).cpu())
        return torch.cat(feats, dim=0).numpy()

    def fid_from_features(self, features):
        fake_mu = np.mean(features, axis=0)
        fake_sigma = np.cov(features, rowvar=False)
        return float(calculate_fid(self.real_mu, self.real_sigma, fake_mu, fake_sigma))

    def fid_from_dir(self, image_dir, num_images=None, image_size=None, verbose=False):
        features, paths = self.features_from_dir(image_dir, image_size, verbose)
        if num_images is not None and len(paths) != num_images:
            raise ValueError(f"Expected {num_images} PNGs, found {len(paths)}")
        return self.fid_from_features(features)

    def fid_from_tensor(self, images):
        return self.fid_from_features(self.features_from_tensor(images))

    # Memorization monitor
    @torch.no_grad()
    def nearest_neighbor_check(self, gen_features, train_dir=DEFAULT_TRAIN_DIR,
                               cache_path=None, top_k=10, verbose=False):
        """Cosine nearest-neighbor distance from generated samples to the training set
        in Inception feature space. Returns (min_dists sorted ascending, top-k pairs).

        Rule of thumb: cosine distance < ~0.02 means near-duplicate -> memorization risk
        (uploading training data == 0 points). Inspect flagged pairs visually.
        """
        if cache_path is None:  # per-train_dir cache to avoid cross-contamination
            cache_path = PROJECT_ROOT / "outputs" / f"inception_feats_{Path(train_dir).name}.npy"
        cache_path = Path(cache_path)
        if cache_path.exists():
            train_feats = np.load(cache_path)
            train_paths = sorted(glob.glob(os.path.join(str(train_dir), "**", "*.png"), recursive=True))
        else:
            train_feats, train_paths = self.features_from_dir(train_dir, verbose=verbose)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, train_feats)

        g = torch.from_numpy(gen_features).float()
        t = torch.from_numpy(train_feats).float()
        g = g / g.norm(dim=1, keepdim=True)
        t = t / t.norm(dim=1, keepdim=True)
        # cosine distance = 1 - cosine similarity
        dists = 1.0 - (g @ t.T)                      # (N_gen, N_train)
        min_dists, min_idx = dists.min(dim=1)
        order = torch.argsort(min_dists)
        pairs = [(int(i), train_paths[int(min_idx[i])], float(min_dists[i])) for i in order[:top_k]]
        return min_dists.numpy(), pairs


def main():
    parser = argparse.ArgumentParser(description="Local FID (exact replica of official scoring)")
    parser.add_argument("--image_dir", required=True, help="Directory of generated PNGs")
    parser.add_argument("--ref_dir", default=str(DEFAULT_REF_DIR))
    parser.add_argument("--num_images", type=int, default=None, help="Strict count check (3000 for final)")
    parser.add_argument("--image_size", type=int, default=None, help="Strict size check (256 for final)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--nn_check", action="store_true", help="Run memorization nearest-neighbor check")
    parser.add_argument("--train_dir", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--json_out", default=None,
                        help="Append result as one JSON line (for grid sweeps)")
    args = parser.parse_args()

    evaluator = FIDEvaluator(args.ref_dir, batch_size=args.batch_size, num_workers=args.num_workers)
    features, paths = evaluator.features_from_dir(args.image_dir, args.image_size, verbose=True)
    if args.num_images is not None and len(paths) != args.num_images:
        raise ValueError(f"Expected {args.num_images} PNGs, found {len(paths)}")
    fid = evaluator.fid_from_features(features)
    print(f"FID = {fid:.4f}  ({len(paths)} images vs {Path(args.ref_dir).name} stats)")

    if args.json_out:
        import json
        import time
        with open(args.json_out, "a") as f:
            f.write(json.dumps({"image_dir": str(args.image_dir), "n": len(paths),
                                "fid": round(fid, 4),
                                "ts": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    if args.nn_check:
        min_dists, pairs = evaluator.nearest_neighbor_check(features, args.train_dir, verbose=True)
        print(f"[NN check] min={min_dists.min():.4f}  p1={np.percentile(min_dists, 1):.4f}  "
              f"median={np.median(min_dists):.4f}")
        n_flag = int((min_dists < 0.02).sum())
        if n_flag > 0:
            print(f"[NN check] WARNING: {n_flag} generated images are near-duplicates of training data!")
        print("[NN check] closest pairs (gen_idx, train_path, cos_dist):")
        for gi, tp, d in pairs:
            print(f"  gen[{gi}] ~ {os.path.basename(tp)}  d={d:.4f}")


if __name__ == "__main__":
    main()
