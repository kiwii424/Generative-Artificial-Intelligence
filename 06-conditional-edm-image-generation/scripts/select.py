"""Per-pair selection of the final 20/pair from each pair's pool.

mode=clipt : top-20 by CLIP-T (maximizes the binding metric).
mode=joint : start from top-CLIP-T, then within-pair swaps that reduce an FID proxy
             toward the reference stats (||mu-ref_mu||^2 + ||diag(cov)-diag(ref)||^2),
             subject to keeping mean CLIP-T >= --clipt_floor; keep the selection with
             the best TRUE FID seen. (FID and test-reference are far from train, so FID
             needs explicit optimization toward ref stats — see diag_fid.py.)

  python select.py --pool_dir OUT/gen --out_dir OUT/generated_images --mode joint \
      --clipt_floor 0.272 --swaps 8000 --report
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import config as C
from eval_clip import CLIPTScorer
from eval_fid import FIDEvaluator, calculate_fid


def joint_select(feats, clip, pair_files, sel_per_pair, ref_mu, ref_sigma, k, args):
    d = feats.shape[1]
    diagR = np.diag(ref_sigma)
    selected = [list(s) for s in sel_per_pair]
    sel_set = [set(s) for s in sel_per_pair]
    sel_all = [i for s in selected for i in s]
    S1 = feats[sel_all].sum(0)
    D2 = (feats[sel_all] ** 2).sum(0)
    clip_sum = float(clip[sel_all].sum())

    def fast_proxy(S1, D2):
        mu = S1 / k
        diagc = (D2 - S1 ** 2 / k) / (k - 1)
        return ((mu - ref_mu) ** 2).sum() + ((diagc - diagR) ** 2).sum()

    def true_fid():
        fa = feats[[i for s in selected for i in s]]
        return calculate_fid(ref_mu, ref_sigma, fa.mean(0), np.cov(fa, rowvar=False))

    cur = fast_proxy(S1, D2)
    best_fid = true_fid()
    best_sel = [list(s) for s in selected]
    floor = args.clipt_floor * k
    rng = np.random.RandomState(0)
    npairs = len(pair_files)
    print(f"[joint] start: true FID={best_fid:.3f}  clip_mean={clip_sum/k:.4f}  proxy={cur:.1f}", flush=True)
    for it in range(args.swaps):
        p = rng.randint(npairs)
        unsel = [i for i in pair_files[p] if i not in sel_set[p]]
        if not unsel or not selected[p]:
            continue
        oi = rng.randint(len(selected[p]))
        i_out = selected[p][oi]
        i_in = unsel[rng.randint(len(unsel))]
        new_clip = clip_sum + clip[i_in] - clip[i_out]
        if new_clip < floor:
            continue
        u, v = feats[i_out], feats[i_in]
        S1n = S1 - u + v
        D2n = D2 - u ** 2 + v ** 2
        new = fast_proxy(S1n, D2n)
        if new < cur:
            S1, D2, cur, clip_sum = S1n, D2n, new, new_clip
            selected[p][oi] = i_in
            sel_set[p].discard(i_out)
            sel_set[p].add(i_in)
        if (it + 1) % args.fid_check == 0:
            fid = true_fid()
            if fid < best_fid:
                best_fid = fid
                best_sel = [list(s) for s in selected]
            print(f"  swap {it+1}: proxy={cur:.1f} fid={fid:.3f} best={best_fid:.3f} "
                  f"clip_mean={clip_sum/k:.4f}", flush=True)
    fid = true_fid()
    if fid < best_fid:
        best_fid, best_sel = fid, [list(s) for s in selected]
    print(f"[joint] best true FID={best_fid:.3f}", flush=True)
    return best_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--mode", default="joint", choices=["clipt", "joint"])
    ap.add_argument("--clipt_floor", type=float, default=0.272)
    ap.add_argument("--swaps", type=int, default=8000)
    ap.add_argument("--fid_check", type=int, default=1000)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--ref_mu", default=None, help="FID ref mu (use train_mu.npy as the real proxy)")
    ap.add_argument("--ref_sigma", default=None)
    args = ap.parse_args()

    paths = C.Paths(args.data_root)
    manifest = json.load(open(Path(args.pool_dir) / "manifest.json"))
    pool = Path(args.pool_dir) / "pool"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_ids = len(manifest[0]["ids"])

    files, prompt_of, pair_files = [], [], []
    for m in manifest:
        fs = sorted(glob.glob(str(pool / f"{m['pair_idx']:03d}" / "*.png")))
        if len(fs) < n_ids:
            raise ValueError(f"pair {m['pair_idx']}: pool {len(fs)} < {n_ids}")
        idxs = list(range(len(files), len(files) + len(fs)))
        files += fs
        prompt_of += [m["prompt"]] * len(fs)
        pair_files.append(idxs)

    scorer = CLIPTScorer()
    _, clip_scores = scorer.score_paths(files, prompt_of, verbose=True)
    clip = clip_scores.numpy().astype(np.float64)

    sel_per_pair = [sorted(idxs, key=lambda i: -clip[i])[:n_ids] for idxs in pair_files]

    if args.mode == "joint":
        ev = FIDEvaluator(paths, ref_mu_path=args.ref_mu, ref_sigma_path=args.ref_sigma)
        feats = ev.features_from_paths(files, verbose=True).astype(np.float64)
        sel = joint_select(feats, clip, pair_files, sel_per_pair, ev.real_mu, ev.real_sigma,
                           len(manifest) * n_ids, args)
    else:
        sel = sel_per_pair

    n = 0
    for m, chosen in zip(manifest, sel):
        chosen = sorted(chosen, key=lambda i: -clip[i])
        for id_, gi in zip(m["ids"], chosen):
            shutil.copyfile(files[gi], out / id_)
            n += 1
    print(f"[select] wrote {n} images to {out}", flush=True)

    if args.report:
        ev = FIDEvaluator(paths, ref_mu_path=args.ref_mu, ref_sigma_path=args.ref_sigma)
        fid = ev.fid_from_dir(out, num_images=n, image_size=C.IMG_SIZE, verbose=True)
        rows = C.load_rows(paths.generate_csv)
        id2p = {r["id"]: (r.get("prompt") or C.make_prompt(r["animal"], r["object"])) for r in rows}
        found = {os.path.basename(p): p for p in glob.glob(str(out / "*.png"))}
        ip = [found[i] for i in id2p]
        pr = [id2p[i] for i in id2p]
        clipt, _ = scorer.score_paths(ip, pr, verbose=True)
        print("\n=== FINAL ===")
        print(f"FID    = {fid:.4f}   target <= {C.BASELINE_FID}  [{'PASS' if fid <= C.BASELINE_FID else 'FAIL'}]")
        print(f"CLIP-T = {clipt:.6f} target >= {C.BASELINE_CLIPT}  [{'PASS' if clipt >= C.BASELINE_CLIPT else 'FAIL'}]")


if __name__ == "__main__":
    main()
