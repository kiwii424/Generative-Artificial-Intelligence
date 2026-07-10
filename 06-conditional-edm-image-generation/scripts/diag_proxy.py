"""Why is local FID (343) so different from the evaluation server's FID (44.74)?
Hypothesis: provided test_mu/sigma != the hidden reference; hidden ref ~ test ~ train.
Compute the SAME generated set's FID vs train-derived stats vs the provided stats."""
import glob
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import config as C
from eval_fid import FIDEvaluator, calculate_fid

paths = C.Paths()
ev = FIDEvaluator(paths)

tr = ev.features_from_paths(sorted(glob.glob(str(paths.trainset / "*.png"))), verbose=False)
tr_mu, tr_sig = tr.mean(0), np.cov(tr, rowvar=False)

gen, _ = ev.features_from_dir("../outputs/sub1/gen_q", image_size=64, verbose=False)
gen_mu, gen_sig = gen.mean(0), np.cov(gen, rowvar=False)

print(f"generated vs PROVIDED test_mu/sigma  : {ev.fid_from_features(gen):8.2f}   (this is the local 'phantom')")
print(f"generated vs TRAIN-derived stats     : {calculate_fid(tr_mu, tr_sig, gen_mu, gen_sig):8.2f}   (evaluation server = 44.74)")
print(f"train     vs PROVIDED test_mu/sigma   : {ev.fid_from_features(tr):8.2f}")
print()
print(f"provided ref_mu  : norm={np.linalg.norm(ev.real_mu):.2f} mean={ev.real_mu.mean():.4f} std={ev.real_mu.std():.4f}")
print(f"train      mu    : norm={np.linalg.norm(tr_mu):.2f} mean={tr_mu.mean():.4f} std={tr_mu.std():.4f}")
print(f"||provided_mu - train_mu||^2 = {((ev.real_mu - tr_mu)**2).sum():.2f}  (cos="
      f"{(ev.real_mu@tr_mu)/(np.linalg.norm(ev.real_mu)*np.linalg.norm(tr_mu)):.3f})")
