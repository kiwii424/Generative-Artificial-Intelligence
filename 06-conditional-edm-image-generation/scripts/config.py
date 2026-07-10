"""Paths, EDM/model/CLIP constants, and seed/device/precision helpers."""
import os
import csv
import random
from pathlib import Path

import numpy as np
import torch

# Paths

def find_data_root(explicit=None):
    if explicit:
        return Path(explicit)
    env = os.environ.get("EDM_DATA_ROOT")
    if env:
        return Path(env)
    # default: parent of scripts/ == the project root
    return Path(__file__).resolve().parents[1]


class Paths:
    def __init__(self, data_root=None):
        self.root = find_data_root(data_root)
        self.dataset = self.root / "dataset"
        self.trainset = self.dataset / "trainset"
        self.train_csv = self.dataset / "train.csv"
        self.generate_csv = self.dataset / "generate.csv"
        self.reference = self.root / "reference"
        self.ref_mu = self.reference / "test_mu.npy"
        self.ref_sigma = self.reference / "test_sigma.npy"

    def __repr__(self):
        return f"Paths(root={self.root})"


# EDM constants
SIGMA_MIN, SIGMA_MAX = 0.002, 80.0
RHO = 7.0
P_MEAN, P_STD = -1.2, 1.2
SIGMA_DATA_FALLBACK = 0.5

# Model
IMG_SIZE = 64
IN_CHANNELS = 3
BASE_CHANNELS = 128
CHANNEL_MULT = (1, 2, 3, 4)        # resolutions 64/32/16/8
NUM_RES_BLOCKS = 2
ATTN_RESOLUTIONS = (16, 8)
NUM_GROUPS = 32
DROPOUT = 0.1
HEAD_CHANNELS = 64
EMB_DIM = BASE_CHANNELS * 4        # 512: time+cond embedding width
ANIMAL_EMB = 128
OBJECT_EMB = 128
CLIP_DIM = 512                     # ViT-B-32 text/image projection dim

# CLIP (must match official scorer)
CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
PROMPT_TEMPLATE = "a {animal} and a {object}"   # literal, matches generate.csv ("a airplane")

# Baselines
BASELINE_FID = 49.2545
BASELINE_CLIPT = 0.2703

# Helpers

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def auto_precision():
    """V100 has no bf16 -> fp16; A100+ -> bf16; cpu/mps -> fp32."""
    if torch.cuda.is_available():
        try:
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        except Exception:
            return "fp16"
    return "fp32"


def amp_dtype(precision):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows(csv_path):
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def label_maps(train_csv):
    """Deterministic sorted label->index maps from train.csv."""
    rows = load_rows(train_csv)
    animals = sorted({r["animal"] for r in rows})
    objects = sorted({r["object"] for r in rows})
    a2i = {a: i for i, a in enumerate(animals)}
    o2i = {o: i for i, o in enumerate(objects)}
    return animals, objects, a2i, o2i


def make_prompt(animal, object_):
    return PROMPT_TEMPLATE.format(animal=animal, object=object_)


def generate_pairs(generate_csv):
    """Ordered unique pairs as they appear in generate.csv; each carries its 20 ids.
    Returns (pairs, rows) where pairs[i] = {animal, object, prompt, ids:[...]}."""
    rows = load_rows(generate_csv)
    pairs = []
    seen = {}
    for r in rows:
        key = (r["animal"], r["object"])
        if key not in seen:
            seen[key] = len(pairs)
            pairs.append({"animal": r["animal"], "object": r["object"],
                          "prompt": r.get("prompt") or make_prompt(r["animal"], r["object"]),
                          "ids": []})
        pairs[seen[key]]["ids"].append(r["id"])
    return pairs, rows
