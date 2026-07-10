"""Compare generated-vs-TRAIN FID against generated-vs-TEST FID to tell whether the gap is intrinsic (train != test) or the generation is off."""
import glob
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import config as C
from eval_fid import FIDEvaluator, calculate_fid
from model import load_model
from edm import generate
from data import build_clip_text_table, clip_table_to_tensor, default_clip_cache, to01

paths = C.Paths()
device = C.get_device()
ev = FIDEvaluator(paths)

fs = sorted(glob.glob(str(paths.trainset / "*.png")))
tr_feats = ev.features_from_paths(fs)
tr_mu, tr_sig = tr_feats.mean(0), np.cov(tr_feats, rowvar=False)

model, ck = load_model("../outputs/run2/checkpoints/best_ema.pt", device)
sd, cfg = ck["sigma_data"], ck["config"]
animals, objects = cfg["animals"], cfg["objects"]
a2i = {a: i for i, a in enumerate(animals)}
o2i = {o: i for i, o in enumerate(objects)}
table = build_clip_text_table(animals, objects, device, cache_path=str(default_clip_cache(paths)))
ct = clip_table_to_tensor(table, animals, objects, a2i, o2i)
pairs, _ = C.generate_pairs(paths.generate_csv)
a_list, o_list = [], []
for p in pairs:
    a_list += [a2i[p["animal"]]] * 20
    o_list += [o2i[p["object"]]] * 20
a_idx = torch.tensor(a_list)
o_idx = torch.tensor(o_list)
clip = ct[a_idx, o_idx]

print(f"step={ck['step']}  TRAIN-vs-TEST FID={ev.fid_from_features(tr_feats):.2f}")
for w in [2, 8]:
    imgs = generate(model, sd, a_idx, o_idx, clip, w=w, n_steps=32, batch_size=200, device=device, seed=0)
    gf = ev.features_from_tensor(to01(imgs))
    gmu, gsig = gf.mean(0), np.cov(gf, rowvar=False)
    print(f"w={w}: gen-vs-TRAIN FID={calculate_fid(tr_mu, tr_sig, gmu, gsig):.2f}  "
          f"gen-vs-TEST FID={ev.fid_from_features(gf):.2f}")
