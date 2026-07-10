"""Step 4: FID gate - the judge for external data batches.

All comparisons at fixed N=5500 (aligned with the baseline set size; FID is
sample-size biased so different-N comparisons are invalid):
  baseline = FID(original 5500 -> ref)
  FID(external batch -> ref)         (subsample 5500 if larger; else report N)
  FID(union subsample 5500 -> ref)   x3 seeds, averaged   <- the decision number

Features are extracted ONCE per directory and cached as .npy; subsampling
operates on feature rows, so re-runs are cheap.

Usage:
  python validate.py --ext_dirs processed/batch1 processed/batch2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from eval_fid import FIDEvaluator  # noqa: E402

TRAIN_DIR = PROJECT_ROOT / "public_data" / "images"
CACHE_DIR = Path(__file__).parent / "feat_cache"
N_FIXED = 5500


def top_level_features(evaluator, image_dir):
    """Features for top-level PNGs only (excludes _dupes/_outliers quarantine)."""
    feats, fpaths = evaluator.features_from_dir(image_dir, verbose=True)
    d = Path(image_dir).resolve()
    keep = [i for i, p in enumerate(fpaths) if Path(p).resolve().parent == d]
    return feats[keep], [fpaths[i] for i in keep]


def cached_features(evaluator, image_dir, tag):
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{tag}.npy"
    if cache.exists():
        return np.load(cache)
    feats, _ = top_level_features(evaluator, image_dir)
    np.save(cache, feats)
    return feats


def fid_of(evaluator, feats):
    return evaluator.fid_from_features(feats)


def subsample_fid(evaluator, feats, n, seeds=(0, 1, 2)):
    if len(feats) <= n:
        return fid_of(evaluator, feats), len(feats)
    vals = []
    for s in seeds:
        idx = np.random.default_rng(s).choice(len(feats), size=n, replace=False)
        vals.append(fid_of(evaluator, feats[idx]))
    return float(np.mean(vals)), n


def cmd_select(args):
    """Per-image Mahalanobis cut against the train feature Gaussian.

    Threshold = train's own q-quantile of Mahalanobis distance, so we only
    drop images that would be outliers *within the training distribution*,
    trimming paintings/masks/blur tails without collapsing covariance.
    Outliers are MOVED to <dir>/_outliers/ and the stale feature cache is
    removed (re-extracted on next validate run).
    """
    import shutil
    evaluator = FIDEvaluator()
    train = cached_features(evaluator, TRAIN_DIR, "train5500")
    mu = train.mean(0)
    cov = np.cov(train, rowvar=False) + args.shrinkage * np.eye(train.shape[1])
    inv = np.linalg.inv(cov)

    t = train - mu
    train_maha = np.einsum("ij,jk,ik->i", t, inv, t)
    thr = float(np.quantile(train_maha, args.q))
    print(f"train maha quantile q={args.q} -> threshold {thr:.1f} "
          f"(train range {train_maha.min():.0f}-{train_maha.max():.0f})")

    for d in args.ext_dirs:
        d = Path(d)
        feats, fpaths = top_level_features(evaluator, d)
        x = feats - mu
        maha = np.einsum("ij,jk,ik->i", x, inv, x)
        out = d / "_outliers"
        n_drop = 0
        for p, m in zip(fpaths, maha):
            if m > thr:
                out.mkdir(exist_ok=True)
                shutil.move(str(p), out / Path(p).name)
                n_drop += 1
        paths = fpaths
        stale = CACHE_DIR / f"ext_{d.name}.npy"
        if stale.exists():
            stale.unlink()
        print(f"{d}: dropped {n_drop}/{len(paths)} (maha > {thr:.0f}), kept {len(paths)-n_drop}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext_dirs", nargs="+", required=True)
    ap.add_argument("--tag", default=None, help="cache tag for the external batch")
    ap.add_argument("--select", action="store_true",
                    help="run Mahalanobis outlier cut instead of the FID gate")
    ap.add_argument("--q", type=float, default=0.99, help="train quantile for the cut")
    ap.add_argument("--shrinkage", type=float, default=0.1)
    args = ap.parse_args()

    if args.select:
        cmd_select(args)
        return

    evaluator = FIDEvaluator()
    train_feats = cached_features(evaluator, TRAIN_DIR, "train5500")
    baseline = fid_of(evaluator, train_feats)
    print(f"baseline  FID(5500 -> ref)          = {baseline:8.3f}  (N={len(train_feats)})")

    ext_feats = []
    for d in args.ext_dirs:
        tag = args.tag or Path(d).name
        ext_feats.append(cached_features(evaluator, d, f"ext_{tag}"))
    ext = np.concatenate(ext_feats)
    fid_ext, n_ext = subsample_fid(evaluator, ext, N_FIXED)
    print(f"external  FID(ext -> ref)           = {fid_ext:8.3f}  (N={n_ext}"
          f"{'' if n_ext == N_FIXED else ' (N != 5500, reference only)'})")

    union = np.concatenate([train_feats, ext])
    fid_union, _ = subsample_fid(evaluator, union, N_FIXED)
    print(f"union     FID(5500+ext sub -> ref)  = {fid_union:8.3f}  (N={N_FIXED}, 3 seeds)")

    # baseline measured at 0.149 -> train/ref are near-identical distributions
    # (same crawl, random split). Any external data will exceed it, so the gate
    # is tiered on the ABSOLUTE distance of the external batch instead;
    # the final arbiter is the p1_ext-vs-p1_base training curve.
    if fid_ext < 5:
        verdict = "ACCEPT (ext dist. very close, mix freely)"
    elif fid_ext < 15:
        verdict = "ACCEPT-CAUTION (usable; consider oversampling the original 5500)"
    else:
        verdict = "REJECT (distribution gap too large, fix alignment or drop batch)"
    print(f"\nGATE: {verdict}\n  fid_ext={fid_ext:.3f}  fid_union={fid_union:.3f}  "
          f"baseline={baseline:.3f}")

    out = {"baseline": baseline, "fid_ext": fid_ext, "n_ext_total": int(len(ext)),
           "fid_union": fid_union, "verdict": verdict, "ext_dirs": args.ext_dirs}
    (Path(__file__).parent / "gate_result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
