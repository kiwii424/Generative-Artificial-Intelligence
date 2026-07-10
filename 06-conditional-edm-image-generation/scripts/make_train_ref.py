"""Save train-derived Inception stats as the LOCAL FID reference proxy.

The provided reference/test_mu.npy is not the official scoring reference (diag_proxy.py);
the official reference ~ test ~ train, so FID-vs-train-stats tracks official FID (+~6).
Writes reference/train_mu.npy and reference/train_sigma.npy.
"""
import glob
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import config as C
from eval_fid import FIDEvaluator

paths = C.Paths()
ev = FIDEvaluator(paths)
fs = sorted(glob.glob(str(paths.trainset / "*.png")))
feats = ev.features_from_paths(fs, verbose=True)
paths.reference.mkdir(parents=True, exist_ok=True)
np.save(paths.reference / "train_mu.npy", feats.mean(0))
np.save(paths.reference / "train_sigma.npy", np.cov(feats, rowvar=False))
print(f"saved train stats from {len(fs)} imgs -> {paths.reference}/train_mu.npy, train_sigma.npy")
