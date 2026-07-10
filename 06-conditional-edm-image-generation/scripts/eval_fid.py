"""Offline FID — exact replica of the official scorer's FID path.

Reuses a prior unconditional-generation FID implementation, repointed at this
project's reference/ + dataset/trainset. inception_v3 IMAGENET1K_V1,
transform_input=False, fc=Identity, Resize(299)+Normalize(0.5); FID via scipy sqrtm.

CLI:  python eval_fid.py --image_dir DIR [--num_images 2000] [--nn_check]
"""
import argparse
import glob
import json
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

import config as C


class FolderDataset(Dataset):
    """Mirrors official FIDDataset: Resize(299)+ToTensor+Normalize(0.5)."""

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
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            raise ValueError(f"{self.image_paths[idx]} size {img.size} != {self.image_size}")
        return self.transform(img)


def get_inception_model():
    m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    m.fc = nn.Identity()
    m.eval()
    return m


def calculate_fid(mu1, sigma1, mu2, sigma2):
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean))


class FIDEvaluator:
    def __init__(self, paths=None, device=None, batch_size=64, num_workers=4,
                 ref_mu_path=None, ref_sigma_path=None):
        self.paths = paths or C.Paths()
        self.device = device or C.get_device()
        self.batch_size = batch_size
        self.num_workers = num_workers
        # NOTE: the provided reference/test_mu.npy is NOT the official scoring reference
        # (see diag_proxy.py). Pass train-derived stats here for a faithful local proxy
        # (official FID ~= FID-vs-train-stats + ~6).
        # Load ref stats only if present; feature extraction (e.g. make_train_ref.py) needs
        # no ref stats, so a missing test_mu/sigma must not block instantiation.
        rmp = ref_mu_path or self.paths.ref_mu
        rsp = ref_sigma_path or self.paths.ref_sigma
        self.real_mu = np.load(rmp) if os.path.exists(rmp) else None
        self.real_sigma = np.load(rsp) if os.path.exists(rsp) else None
        self.model = get_inception_model().to(self.device)
        self._tnorm = transforms.Normalize([0.5] * 3, [0.5] * 3)

    @torch.no_grad()
    def _feats_from_loader(self, loader, verbose=False):
        feats = []
        from tqdm import tqdm
        for batch in tqdm(loader, desc="Inception", disable=not verbose, ncols=0):
            feats.append(self.model(batch.to(self.device)).cpu())
        return torch.cat(feats).numpy()

    @torch.no_grad()
    def features_from_dir(self, image_dir, image_size=None, verbose=False):
        paths = sorted(glob.glob(os.path.join(str(image_dir), "**", "*.png"), recursive=True))
        if not paths:
            raise ValueError(f"No PNGs in {image_dir}")
        loader = DataLoader(FolderDataset(paths, image_size), batch_size=self.batch_size,
                            shuffle=False, num_workers=self.num_workers,
                            pin_memory=(self.device.type == "cuda"))
        return self._feats_from_loader(loader, verbose), paths

    @torch.no_grad()
    def features_from_paths(self, paths, verbose=False):
        loader = DataLoader(FolderDataset(paths), batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers, pin_memory=(self.device.type == "cuda"))
        return self._feats_from_loader(loader, verbose)

    @torch.no_grad()
    def features_from_tensor(self, images01):
        """images01: (N,3,H,W) in [0,1]. Approximate (used for fast inline eval)."""
        feats = []
        for i in range(0, images01.shape[0], self.batch_size):
            b = images01[i:i + self.batch_size].to(self.device, dtype=torch.float32)
            b = torch.nn.functional.interpolate(b, size=(299, 299), mode="bilinear",
                                                align_corners=False, antialias=True)
            feats.append(self.model(self._tnorm(b)).cpu())
        return torch.cat(feats).numpy()

    def fid_from_features(self, features):
        return calculate_fid(self.real_mu, self.real_sigma,
                             np.mean(features, axis=0), np.cov(features, rowvar=False))

    def fid_from_dir(self, image_dir, num_images=None, image_size=None, verbose=False):
        feats, paths = self.features_from_dir(image_dir, image_size, verbose)
        if num_images is not None and len(paths) != num_images:
            raise ValueError(f"Expected {num_images} PNGs, found {len(paths)}")
        return self.fid_from_features(feats)

    def fid_from_tensor(self, images01):
        return self.fid_from_features(self.features_from_tensor(images01))

    @torch.no_grad()
    def nearest_neighbor_check(self, gen_features, train_dir=None, cache_path=None, top_k=10, verbose=False):
        """Cosine NN distance gen->train in Inception space. <0.02 => memorization risk."""
        train_dir = train_dir or str(self.paths.trainset)
        if cache_path is None:
            cache_path = self.paths.root / "outputs" / "inception_feats_trainset.npy"
        cache_path = Path(cache_path)
        if cache_path.exists():
            train_feats = np.load(cache_path)
        else:
            train_feats = self.features_from_paths(
                sorted(glob.glob(os.path.join(train_dir, "**", "*.png"), recursive=True)), verbose)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, train_feats)
        g = torch.from_numpy(gen_features).float()
        t = torch.from_numpy(train_feats).float()
        g = g / g.norm(dim=1, keepdim=True)
        t = t / t.norm(dim=1, keepdim=True)
        dists = 1.0 - (g @ t.T)
        min_dists, _ = dists.min(dim=1)
        return min_dists.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--num_images", type=int, default=None)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--nn_check", action="store_true")
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--ref_mu", default=None, help="ref mu (use train_mu.npy as real proxy)")
    ap.add_argument("--ref_sigma", default=None)
    args = ap.parse_args()

    ev = FIDEvaluator(C.Paths(args.data_root), batch_size=args.batch_size,
                      ref_mu_path=args.ref_mu, ref_sigma_path=args.ref_sigma)
    feats, paths = ev.features_from_dir(args.image_dir, args.image_size, verbose=True)
    if args.num_images is not None and len(paths) != args.num_images:
        raise ValueError(f"Expected {args.num_images} PNGs, found {len(paths)}")
    fid = ev.fid_from_features(feats)
    print(f"FID = {fid:.4f}  ({len(paths)} images)")
    if args.nn_check:
        md = ev.nearest_neighbor_check(feats, verbose=True)
        nflag = int((md < 0.02).sum())
        print(f"[NN] min={md.min():.4f} p1={np.percentile(md,1):.4f} median={np.median(md):.4f} flagged(<0.02)={nflag}")
    if args.json_out:
        import time
        with open(args.json_out, "a") as f:
            f.write(json.dumps({"image_dir": str(args.image_dir), "n": len(paths),
                                "fid": round(fid, 4), "ts": time.strftime("%F %T")}) + "\n")


if __name__ == "__main__":
    main()
