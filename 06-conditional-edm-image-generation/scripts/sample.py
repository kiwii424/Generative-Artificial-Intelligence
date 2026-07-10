"""Generate an oversampled pool per pair with a chosen CFG config, save to disk.
select.py then picks the final 20 per pair. (pool_per_pair=20 => no oversampling.)

  python sample.py --ckpt OUT/checkpoints/best_ema.pt --out_dir OUT/gen \
      --w 3 --steps 32 --pool_per_pair 64
"""
import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.amp import autocast

import config as C
from model import load_model
from edm import generate
from data import (build_clip_text_table, clip_table_to_tensor, default_clip_cache, save_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--w", type=float, default=3.0)
    ap.add_argument("--interval_lo", type=float, default=0.0, help="<=0 disables interval")
    ap.add_argument("--interval_hi", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--pool_per_pair", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name_prefix", default="", help="PNG filename prefix; lets multiple "
                    "w-runs share one pool dir (e.g. w8_/w5_) for a mixed-w pool")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    device = C.get_device()
    paths = C.Paths(args.data_root)
    model, ck = load_model(args.ckpt, device)
    sigma_data = ck["sigma_data"]
    cfg = ck["config"]
    animals, objects = cfg["animals"], cfg["objects"]
    a2i = {a: i for i, a in enumerate(animals)}
    o2i = {o: i for i, o in enumerate(objects)}
    table = build_clip_text_table(animals, objects, device, cache_path=str(default_clip_cache(paths)))
    clip_tensor = clip_table_to_tensor(table, animals, objects, a2i, o2i)
    pairs, _ = C.generate_pairs(paths.generate_csv)
    interval = None if args.interval_lo <= 0 else (args.interval_lo, args.interval_hi)

    out = Path(args.out_dir)
    pool = out / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    ctx = autocast("cuda", dtype=torch.float16) if (args.amp and device.type == "cuda") else nullcontext()

    manifest = []
    print(f"[sample] ckpt={args.ckpt} w={args.w} interval={interval} steps={args.steps} "
          f"pool_per_pair={args.pool_per_pair} sigma_data={sigma_data:.4f}", flush=True)
    for pi, p in enumerate(pairs):
        ai, oi = a2i[p["animal"]], o2i[p["object"]]
        n = args.pool_per_pair
        a_idx = torch.full((n,), ai, dtype=torch.long)
        o_idx = torch.full((n,), oi, dtype=torch.long)
        clip = clip_tensor[a_idx, o_idx]
        with ctx:
            imgs = generate(model, sigma_data, a_idx, o_idx, clip, w=args.w, interval=interval,
                            n_steps=args.steps, batch_size=args.batch_size, device=device,
                            seed=args.seed + pi * 1000)
        d = pool / f"{pi:03d}"
        d.mkdir(exist_ok=True)
        for k in range(imgs.shape[0]):
            save_png(imgs[k], d / f"{args.name_prefix}{k:04d}.png")
        manifest.append({"pair_idx": pi, "animal": p["animal"], "object": p["object"],
                         "prompt": p["prompt"], "ids": p["ids"]})
        if (pi + 1) % 10 == 0:
            print(f"  {pi+1}/{len(pairs)} pairs", flush=True)
    json.dump(manifest, open(out / "manifest.json", "w"))
    print(f"[sample] pool written to {pool} ({len(pairs)} pairs x {args.pool_per_pair})", flush=True)


if __name__ == "__main__":
    main()
