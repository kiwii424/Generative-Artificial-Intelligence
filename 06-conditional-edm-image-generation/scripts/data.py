"""Pixel-space [-1,1] dataset, CLIP text-embedding cache, sigma_data, and image I/O."""
import glob
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

import config as C


# Image I/O

def load_image_tensor(path):
    """PNG -> (3,H,W) float in [-1,1]."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)  # (H,W,3) 0..255
    return torch.from_numpy(arr).permute(2, 0, 1) / 127.5 - 1.0


def to_uint8(x):
    """x: (...,3,H,W) in [-1,1] -> uint8 tensor, same leading dims."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)


def to01(x):
    """[-1,1] -> [0,1] (for FID features_from_tensor)."""
    return (x.clamp(-1, 1) + 1) / 2


def save_png(x, path):
    """x: (3,H,W) in [-1,1]."""
    arr = to_uint8(x).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def tensor_to_pil(x):
    """x: (3,H,W) in [-1,1] -> PIL.Image (8-bit, matches official-scorer round-trip)."""
    return Image.fromarray(to_uint8(x).permute(1, 2, 0).cpu().numpy())


def save_grid(images, path, nrow=8):
    """images: (N,3,H,W) in [-1,1] -> tiled PNG montage (PIL, no torchvision)."""
    n = images.shape[0]
    H, W = images.shape[2], images.shape[3]
    nrows = (n + nrow - 1) // nrow
    arr = to_uint8(images).permute(0, 2, 3, 1).cpu().numpy()
    grid = Image.new("RGB", (nrow * W, nrows * H))
    for i in range(n):
        r, c = divmod(i, nrow)
        grid.paste(Image.fromarray(arr[i]), (c * W, r * H))
    grid.save(path)


# CLIP text-embedding cache

@torch.no_grad()
def build_clip_text_table(animals, objects, device, cache_path=None, normalize=True):
    """(animal,object) -> normalized (512,) text embedding from the SAME CLIP as the
    scorer. Cached to disk so training/sampling never reload CLIP."""
    if cache_path and Path(cache_path).exists():
        return torch.load(cache_path)
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(C.CLIP_MODEL, pretrained=C.CLIP_PRETRAINED)
    tokenizer = open_clip.get_tokenizer(C.CLIP_MODEL)
    model = model.to(device).eval()
    table = {}
    for a in animals:
        for o in objects:
            tok = tokenizer([C.make_prompt(a, o)]).to(device)
            emb = model.encode_text(tok)[0].float()
            if normalize:
                emb = emb / emb.norm()
            table[(a, o)] = emb.cpu()
    del model
    if cache_path:
        torch.save(table, cache_path)
    return table


def default_clip_cache(paths_obj):
    p = paths_obj.root / "outputs"
    p.mkdir(parents=True, exist_ok=True)
    return p / "clip_text_table.pt"


def clip_table_to_tensor(table, animals, objects, a2i, o2i):
    """dict -> (n_a, n_o, 512) tensor indexed by [a_idx, o_idx]."""
    n_a, n_o = len(animals), len(objects)
    dim = next(iter(table.values())).shape[0]
    t = torch.zeros(n_a, n_o, dim)
    for (a, o), e in table.items():
        t[a2i[a], o2i[o]] = e
    return t


# Dataset

class BrainrotDataset(Dataset):
    def __init__(self, paths, labels, a2i, o2i, clip_table, hflip=True):
        self.paths = paths
        self.labels = labels                  # list of (animal, object)
        self.a2i, self.o2i = a2i, o2i
        self.clip_table = clip_table          # dict (a,o)->(512,)
        self.hflip = hflip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_image_tensor(self.paths[idx])
        if self.hflip and torch.rand(()) < 0.5:
            img = torch.flip(img, [2])
        a, o = self.labels[idx]
        return img, self.a2i[a], self.o2i[o], self.clip_table[(a, o)]


def build_train_dataset(paths_obj, clip_table, a2i, o2i, hflip=True):
    rows = C.load_rows(paths_obj.train_csv)
    img_paths = [str(paths_obj.trainset / r["id"]) for r in rows]
    labels = [(r["animal"], r["object"]) for r in rows]
    return BrainrotDataset(img_paths, labels, a2i, o2i, clip_table, hflip)


def train_paths_and_prompts(paths_obj):
    """For floor.py: all train image paths + their prompt strings."""
    rows = C.load_rows(paths_obj.train_csv)
    img_paths = [str(paths_obj.trainset / r["id"]) for r in rows]
    prompts = [C.make_prompt(r["animal"], r["object"]) for r in rows]
    return img_paths, prompts


# sigma_data

@torch.no_grad()
def measure_sigma_data(paths_obj, max_n=3000):
    rows = C.load_rows(paths_obj.train_csv)
    img_paths = [str(paths_obj.trainset / r["id"]) for r in rows]
    idx = np.linspace(0, len(img_paths) - 1, min(max_n, len(img_paths))).astype(int)
    x = torch.stack([load_image_tensor(img_paths[i]) for i in idx])
    return float(x.std().item())
