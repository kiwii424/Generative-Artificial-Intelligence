"""Tier-0 floor anchors (decision-grade, run before training):
  (a) FID(2000 train subset -> test stats)  = FID floor (how easy is FID<=49.2545)
  (b) CLIP-T(train imgs vs prompts)         = CLIP-T ceiling (how far is >=0.2703)
"""
import argparse

import numpy as np

import config as C
from eval_fid import FIDEvaluator
from eval_clip import CLIPTScorer
from data import train_paths_and_prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--n_fid", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_all", action="store_true", help="skip all-train FID (slower)")
    args = ap.parse_args()

    paths = C.Paths(args.data_root)
    img_paths, prompts = train_paths_and_prompts(paths)
    print(f"train images: {len(img_paths)}")

    ev = FIDEvaluator(paths)
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(img_paths), size=min(args.n_fid, len(img_paths)), replace=False)
    sub = [img_paths[i] for i in idx]
    fid = ev.fid_from_features(ev.features_from_paths(sub, verbose=True))
    print(f"[FID floor] {len(sub)} train vs test stats: FID = {fid:.4f}")

    fid_all = None
    if not args.skip_all:
        fid_all = ev.fid_from_features(ev.features_from_paths(img_paths, verbose=True))
        print(f"[FID floor] all {len(img_paths)} train vs test stats: FID = {fid_all:.4f}")

    scorer = CLIPTScorer()
    clipt, per = scorer.score_paths(img_paths, prompts, verbose=True)
    print(f"[CLIP-T ceiling] {len(img_paths)} train vs prompts: CLIP-T = {clipt:.6f}")

    print("\n=== FLOOR SUMMARY ===")
    print(f"FID floor (n={len(sub)})  = {fid:.4f}   target <= {C.BASELINE_FID}  "
          f"({'HEADROOM' if fid < C.BASELINE_FID else 'PROBLEM'})")
    if fid_all is not None:
        print(f"FID floor (all)       = {fid_all:.4f}")
    print(f"CLIP-T ceiling        = {clipt:.6f} target >= {C.BASELINE_CLIPT}  "
          f"(ceiling margin {clipt - C.BASELINE_CLIPT:+.4f})")
    print(f"CLIP-T per-image: min={per.min():.4f} p10={np.percentile(per.numpy(),10):.4f} "
          f"median={per.median():.4f} max={per.max():.4f}")


if __name__ == "__main__":
    main()
