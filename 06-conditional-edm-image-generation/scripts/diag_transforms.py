"""Reverse-engineer the test distribution: which transform of train images gets
LOW FID vs the reference stats? Whatever collapses FID reveals the test style."""
import glob
import io
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

import config as C
from eval_fid import FIDEvaluator
from data import load_image_tensor

paths = C.Paths()
ev = FIDEvaluator(paths)
fs = sorted(glob.glob(str(paths.trainset / "*.png")))
rng = np.random.RandomState(0)
idx = rng.choice(len(fs), 2000, replace=False)
imgs = torch.stack([load_image_tensor(fs[i]) for i in idx])      # (2000,3,64,64) [-1,1]
img01 = (imgs.clamp(-1, 1) + 1) / 2


def fid_of(x01):
    return ev.fid_from_features(ev.features_from_tensor(x01))


def downup(x, r):
    return F.interpolate(F.interpolate(x, size=r, mode="bilinear", align_corners=False),
                         size=64, mode="bilinear", align_corners=False)


def gblur(x, k, s):
    return TF.gaussian_blur(x, kernel_size=k, sigma=s)


def jpeg(x01, q):
    out = []
    for i in range(x01.shape[0]):
        im = Image.fromarray((x01[i].permute(1, 2, 0).numpy() * 255).astype("uint8"))
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=q)
        b.seek(0)
        out.append(torch.from_numpy(np.asarray(Image.open(b).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1))
    return torch.stack(out)


print(f"identity            FID={fid_of(img01):.2f}")
for s in [0.5, 1.0, 1.5, 2.0, 3.0]:
    print(f"blur sigma={s:<4}      FID={fid_of(gblur(img01, 5, s)):.2f}")
for r in [48, 32, 24, 16, 8]:
    print(f"down{r}->up64        FID={fid_of(downup(img01, r)):.2f}")
for q in [70, 40, 20, 10]:
    print(f"jpeg q={q:<3}         FID={fid_of(jpeg(img01, q)):.2f}")
print(f"grayscale           FID={fid_of(TF.rgb_to_grayscale(img01, 3)):.2f}")
for b in [0.7, 1.3]:
    print(f"brightness x{b}     FID={fid_of((img01 * b).clamp(0, 1)):.2f}")
for c in [0.6, 1.5]:
    print(f"contrast x{c}       FID={fid_of(TF.adjust_contrast(img01, c)):.2f}")
for sat in [0.5, 1.5]:
    print(f"saturation x{sat}    FID={fid_of(TF.adjust_saturation(img01, sat)):.2f}")
