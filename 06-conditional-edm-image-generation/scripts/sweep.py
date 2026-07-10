"""CFG w x guidance-interval sweep -> FID / CLIP-T Pareto on a fixed eval set.
Pick the config that clears both baselines (+margin) with lowest FID.

  python sweep.py --ckpt OUT/checkpoints/best_ema.pt --per_pair 20 \
      --ws 1,2,3,4,5 --intervals "none;0.5,10" --steps 24 --amp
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
from data import (build_clip_text_table, clip_table_to_tensor, default_clip_cache,
                  to01, tensor_to_pil)
from eval_fid import FIDEvaluator
from eval_clip import CLIPTScorer


def parse_intervals(s):
    out = []
    for tok in s.split(";"):
        tok = tok.strip()
        if tok.lower() == "none":
            out.append(None)
        else:
            lo, hi = tok.split(",")
            out.append((float(lo), float(hi)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--per_pair", type=int, default=20)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--ws", default="1,1.5,2,3,4,5")
    ap.add_argument("--intervals", default="none;0.5,10")
    ap.add_argument("--batch_size", type=int, default=250)
    ap.add_argument("--seed", type=int, default=777)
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

    a_list, o_list, prompts = [], [], []
    for p in pairs:
        a_list += [a2i[p["animal"]]] * args.per_pair
        o_list += [o2i[p["object"]]] * args.per_pair
        prompts += [p["prompt"]] * args.per_pair
    a_idx = torch.tensor(a_list, dtype=torch.long)
    o_idx = torch.tensor(o_list, dtype=torch.long)
    clip = clip_tensor[a_idx, o_idx]

    fid_ev = FIDEvaluator(paths, device=device)
    clip_scorer = CLIPTScorer(device=device)
    ctx = autocast("cuda", dtype=torch.float16) if (args.amp and device.type == "cuda") else nullcontext()

    ws = [float(x) for x in args.ws.split(",")]
    intervals = parse_intervals(args.intervals)
    results = []
    out_log = Path(args.ckpt).parent.parent / "sweep.jsonl"
    print(f"[sweep] {len(a_idx)} imgs/config, steps={args.steps}, ws={ws}, intervals={intervals}", flush=True)
    for interval in intervals:
        for w in ws:
            if interval is not None and w == 1.0:
                continue  # interval has no effect at w=1
            with ctx:
                imgs = generate(model, sigma_data, a_idx, o_idx, clip, w=w, interval=interval,
                                n_steps=args.steps, batch_size=args.batch_size, device=device,
                                seed=args.seed)
            fid = fid_ev.fid_from_tensor(to01(imgs))
            ct, _ = clip_scorer.score_pils([tensor_to_pil(x) for x in imgs], prompts)
            passed = (fid <= C.BASELINE_FID) and (ct >= C.BASELINE_CLIPT)
            rec = {"w": w, "interval": interval, "steps": args.steps,
                   "fid": round(fid, 3), "clipt": round(ct, 4), "pass": passed}
            results.append(rec)
            print(f"  w={w:<4} interval={str(interval):<11} FID={fid:7.3f} CLIP-T={ct:.4f} "
                  f"{'PASS' if passed else ''}", flush=True)

    results.sort(key=lambda r: (not r["pass"], r["fid"]))
    with open(out_log, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("\n=== SWEEP (sorted: passing first, then lowest FID) ===")
    for r in results:
        print(f"  w={r['w']:<4} interval={str(r['interval']):<11} FID={r['fid']:7.3f} "
              f"CLIP-T={r['clipt']:.4f} {'PASS' if r['pass'] else ''}")
    pas = [r for r in results if r["pass"]]
    if pas:
        b = pas[0]
        print(f"\nPICK: w={b['w']} interval={b['interval']} (FID {b['fid']}, CLIP-T {b['clipt']}) "
              f"-> sample with margin; selection adds CLIP-T headroom.")
    else:
        print("\nNo config passes un-selected; rely on selection (top-20) for CLIP-T lift, "
              "pick highest CLIP-T with FID<=baseline.")


if __name__ == "__main__":
    main()
