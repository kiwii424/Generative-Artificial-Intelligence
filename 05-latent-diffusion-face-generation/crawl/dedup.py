"""Step 3: dedup - exact (sha256) + near-dup (phash) + cross-dedup vs the 5500.

Duplicates are MOVED to <dir>/_dupes/ (never deleted) with a report.

Usage:
  python dedup.py --dirs processed/batch1 processed/batch2 [--hamming 8]
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "public_data" / "images"


def file_sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phash64(p):
    return int(str(imagehash.phash(Image.open(p).convert("RGB"))), 16)


def hamming_matrix(a, b):
    """a: (N,) uint64, b: (M,) uint64 -> (N,M) hamming distances (chunked)."""
    out = np.empty((len(a), len(b)), dtype=np.uint8)
    bb = b[None, :]
    for i in range(0, len(a), 512):
        x = np.bitwise_xor(a[i:i + 512, None], bb)
        # popcount via unpackbits on the 8 bytes
        out[i:i + 512] = np.unpackbits(x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8),
                                       axis=2).sum(axis=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--hamming", type=int, default=4,
                    help="aligned face crops share global layout; >4 over-kills "
                         "(verified: hamming 8 flagged 76 false cross-train dups)")
    ap.add_argument("--train_dir", default=str(TRAIN_DIR))
    args = ap.parse_args()

    ext_paths = []
    for d in args.dirs:
        ext_paths += sorted(p for p in Path(d).glob("*.png"))
    print(f"{len(ext_paths)} external images")

    # exact dedup within external
    seen, exact_dupes = {}, []
    for p in tqdm(ext_paths, desc="sha256", ncols=0):
        h = file_sha256(p)
        if h in seen:
            exact_dupes.append(p)
        else:
            seen[h] = p
    keep = [p for p in ext_paths if p not in set(exact_dupes)]

    # phash
    print("Computing phash (external)...")
    ext_hash = np.array([phash64(p) for p in tqdm(keep, ncols=0)], dtype=np.uint64)
    print("Computing phash (train 5500)...")
    train_paths = sorted(Path(args.train_dir).glob("*.png"))
    cache = Path(__file__).parent / "train_phash.npy"
    if cache.exists():
        train_hash = np.load(cache)
    else:
        train_hash = np.array([phash64(p) for p in tqdm(train_paths, ncols=0)], dtype=np.uint64)
        np.save(cache, train_hash)

    # near-dup within external (upper triangle)
    near_dupes = set()
    dm = hamming_matrix(ext_hash, ext_hash)
    np.fill_diagonal(dm, 255)
    for i in range(len(keep)):
        if i in near_dupes:
            continue
        for j in np.nonzero(dm[i] <= args.hamming)[0]:
            if j > i:
                near_dupes.add(int(j))

    # cross-dup vs train: phash candidate -> confirm with Inception feature
    # cosine distance (aligned faces collide on phash; features separate people)
    dm_t = hamming_matrix(ext_hash, train_hash)
    cand = [(i, int(dm_t[i].argmin())) for i in range(len(keep))
            if dm_t[i].min() <= args.hamming]
    cross = set()
    if cand:
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "code"))
        from eval_fid import FIDEvaluator
        import torch
        ev = FIDEvaluator()
        ext_feats = ev.features_from_tensor(torch.stack([
            torch.from_numpy(np.array(Image.open(keep[i]).convert("RGB"))).permute(2, 0, 1).float() / 255
            for i, _ in cand]))
        tr_feats = ev.features_from_tensor(torch.stack([
            torch.from_numpy(np.array(Image.open(train_paths[j]).convert("RGB"))).permute(2, 0, 1).float() / 255
            for _, j in cand]))
        a = ext_feats / np.linalg.norm(ext_feats, axis=1, keepdims=True)
        b = tr_feats / np.linalg.norm(tr_feats, axis=1, keepdims=True)
        cos_d = 1 - (a * b).sum(1)
        cross = {cand[k][0] for k in range(len(cand)) if cos_d[k] < 0.05}
        print(f"cross-train: {len(cand)} phash candidates -> {len(cross)} confirmed by features")

    drop_idx = near_dupes | cross
    report = {"external": len(ext_paths), "exact_dupes": len(exact_dupes),
              "near_dupes": len(near_dupes), "cross_train_dupes": len(cross),
              "kept": len(keep) - len(drop_idx)}

    for p in exact_dupes:
        q = p.parent / "_dupes"
        q.mkdir(exist_ok=True)
        shutil.move(str(p), q / p.name)
    for i in sorted(drop_idx):
        p = keep[i]
        q = p.parent / "_dupes"
        q.mkdir(exist_ok=True)
        shutil.move(str(p), q / p.name)

    print(json.dumps(report, indent=2))
    (Path(args.dirs[0]) / "_dedup_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
