"""Check whether the feature pipeline is self-consistent and whether the reference stats match the computed train-image features."""
import glob
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import config as C
from eval_fid import FIDEvaluator, calculate_fid

paths = C.Paths()
ev = FIDEvaluator(paths)
allp = sorted(glob.glob(str(paths.trainset / "*.png")))
rng = np.random.RandomState(0)
rng.shuffle(allp)
A, B = allp[:2000], allp[2000:]
print(f"train images: {len(allp)} | A={len(A)} B={len(B)}")

fa = ev.features_from_paths(A)
fb = ev.features_from_paths(B)
muA, sgA = fa.mean(0), np.cov(fa, rowvar=False)
muB, sgB = fb.mean(0), np.cov(fb, rowvar=False)

print(f"\nfeature stats: A.shape={fa.shape}")
print(f"ref_mu     norm={np.linalg.norm(ev.real_mu):.3f}  mean={ev.real_mu.mean():.4f}  std={ev.real_mu.std():.4f}")
print(f"trainA mu  norm={np.linalg.norm(muA):.3f}  mean={muA.mean():.4f}  std={muA.std():.4f}")
print(f"ref_sigma  diag_mean={np.diag(ev.real_sigma).mean():.4f}  trace={np.trace(ev.real_sigma):.1f}")
print(f"trainA sig diag_mean={np.diag(sgA).mean():.4f}  trace={np.trace(sgA):.1f}")
print(f"||ref_mu - trainA_mu||^2 = {((ev.real_mu - muA)**2).sum():.3f}")

print(f"\nFID(trainA vs trainB)  = {calculate_fid(muA, sgA, muB, sgB):.4f}   (same-dist; should be small)")
print(f"FID(trainA vs ref)     = {calculate_fid(ev.real_mu, ev.real_sigma, muA, sgA):.4f}")
print(f"FID(trainB vs ref)     = {calculate_fid(ev.real_mu, ev.real_sigma, muB, sgB):.4f}")
# all-train (4799) vs ref — more samples => fuller rank
fall = np.concatenate([fa, fb], 0)
print(f"FID(all 4799 vs ref)   = {calculate_fid(ev.real_mu, ev.real_sigma, fall.mean(0), np.cov(fall, rowvar=False)):.4f}")
