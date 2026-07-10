"""One-command reproduction.

Two ways to provide the model:
    --mode pretrained   (default) use the trained checkpoints in model/
    --mode scratch                train a fresh EDM, then generate


Examples:
    python code/reproduce.py                         # use provided model -> regenerate results/
    python code/reproduce.py --mode scratch          # train from scratch, then generate
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent         
ROOT = HERE.parent if HERE.name == "code" else HERE                               
SRC = HERE / "src"                              

DEF_DATA = ROOT / "public_data" / "images"
DEF_REF = ROOT / "ref"
DEF_DMAIN = ROOT / "model" / "edm_long_best_ema"
DEF_DBAD = ROOT / "model" / "edm_long_ema_004000_Dbad"
DEF_OUT = ROOT / "results"
WORK = ROOT / "outputs"
CACHE = WORK / "latent_cache.pt"
POOL = WORK / "pool"


def run(title, argv):
    print("\n" + "=" * 72 + f"\n[reproduce] {title}\n" + "=" * 72, flush=True)
    print("  $ " + " ".join(shlex.quote(str(a)) for a in argv) + "\n", flush=True)
    r = subprocess.run([str(a) for a in argv], cwd=str(SRC))
    if r.returncode != 0:
        sys.exit(f"[reproduce] STEP FAILED: {title} (exit {r.returncode})")


def need(path, what, howto):
    if not Path(path).exists():
        sys.exit(
            f"\n[reproduce] missing required input: {what}\n"
            f"  expected at: {path}\n"
            f"  {howto}\n"
            f"  (or pass an explicit path with the matching flag)\n"
        )


def main():
    p = argparse.ArgumentParser(description="One-command reproduction of the v4 result.")
    p.add_argument("--mode", choices=["pretrained", "scratch"], default="pretrained")
    # model inputs (pretrained mode)
    p.add_argument("--model_dir", default=str(DEF_DMAIN), help="D_main checkpoint (pretrained mode)")
    p.add_argument("--d_bad_dir", default=str(DEF_DBAD), help="D_bad early-EMA checkpoint (pretrained mode)")
    # data placement
    p.add_argument("--data_dir", default=str(DEF_DATA), help="5500 training images")
    p.add_argument("--ref_dir", default=str(DEF_REF), help="dir with test_mu.npy / test_sigma.npy")
    p.add_argument("--out_dir", default=str(DEF_OUT), help="where the 3000 PNGs are written")
    # generation knobs
    p.add_argument("--pool_size", type=int, default=50000)
    p.add_argument("--select_k", type=int, default=3000)
    p.add_argument("--swaps", type=int, default=40000)
    p.add_argument("--guidance_w", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--gen_batch", type=int, default=256)
    p.add_argument("--decode_batch", type=int, default=64)
    p.add_argument("--pool_seed", type=int, default=123)
    # training knobs (scratch mode)
    p.add_argument("--max_steps", type=int, default=80000)
    p.add_argument("--train_batch", type=int, default=128)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--variant", default="base", choices=["base", "large", "tiny"])
    p.add_argument("--mixed_precision", default=None,
                   help="scratch training precision; default fp16 (use bf16 on A100, no on CPU/MPS)")
    p.add_argument("--save_every", type=int, default=4000, help="must divide into the D_bad snapshot step")
    p.add_argument("--dbad_step", type=int, default=4000, help="snapshot step used as D_bad (scratch mode)")
    # control
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--skip_nn", action="store_true", help="skip the (slow) memorization nearest-neighbor check")
    p.add_argument("--quick", action="store_true",
                   help="tiny smoke run: small pool/swaps, validates wiring only (FID not meaningful)")
    args = p.parse_args()

    if args.quick:
        args.pool_size, args.select_k, args.swaps = 64, 32, 100
        args.max_steps = min(args.max_steps, 200)
        args.save_every = args.dbad_step = min(args.save_every, 100)

    data_dir = Path(args.data_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    out_dir = Path(args.out_dir)
    WORK.mkdir(parents=True, exist_ok=True)

    print(f"[reproduce] project root: {ROOT}")
    print(f"[reproduce] mode: {args.mode}   pool={args.pool_size} select={args.select_k} swaps={args.swaps}")
    print(f"[reproduce] expected inputs (place by hand if absent):")
    print(f"             training images : {data_dir}")
    print(f"             FID reference    : {ref_dir}/test_mu.npy, test_sigma.npy")

    need(data_dir, "training images (5500 face PNGs)",
         "place the training images under public_data/images/ here")
    need(ref_dir / "test_mu.npy", "FID reference mean",
         "place the FID reference ref/test_mu.npy + test_sigma.npy here")
    need(ref_dir / "test_sigma.npy", "FID reference covariance",
         "place the FID reference ref/test_mu.npy + test_sigma.npy here")

    # pool.py and fidselect.py read the reference from <root>/ref (repo layout).
    # If a different --ref_dir was given, link it into place so those steps find it.
    created_link = None
    if ref_dir != DEF_REF.resolve():
        if not DEF_REF.exists():
            DEF_REF.symlink_to(ref_dir)
            created_link = DEF_REF
            print(f"[reproduce] linked {DEF_REF} -> {ref_dir}")
        elif DEF_REF.resolve() != ref_dir:
            sys.exit(f"[reproduce] {DEF_REF} exists and differs from --ref_dir; "
                     f"remove it or place the reference there directly.")

    try:
        # ---- step 1: latent cache (needed for training AND moment-matching) ----
        if not CACHE.exists():
            run("[1/6] pre-encode VAE latent cache",
                [sys.executable, SRC / "dataset.py",
                 "--image_dir", data_dir, "--cache_path", CACHE])
        else:
            print(f"\n[reproduce] latent cache already present: {CACHE} (skipping encode)")

        # ---- step 2: train from scratch (optional) ----
        if args.mode == "scratch":
            mp = args.mixed_precision or "fp16"   # validated run used fp16 (V100); use "bf16" on A100, "no" on CPU/MPS
            run("[2/6] train EDM from scratch",
                [sys.executable, SRC / "edm.py", "train",
                 "--run_name", "p2_edm", "--variant", args.variant,
                 "--batch_size", args.train_batch, "--grad_accum", args.grad_accum,
                 "--max_steps", args.max_steps, "--lr", args.lr,
                 "--save_ema_snapshots", "--save_every", args.save_every,
                 "--eval_every", 2000, "--cache_path", CACHE,
                 "--mixed_precision", mp])
            model_dir = ROOT / "outputs" / "p2_edm" / "checkpoints" / "best_ema"
            d_bad_dir = ROOT / "outputs" / "p2_edm" / "checkpoints" / "snapshots" / f"ema_{args.dbad_step:06d}"
        else:
            model_dir = Path(args.model_dir)
            d_bad_dir = Path(args.d_bad_dir)

        need(model_dir, "D_main checkpoint", "train first (--mode scratch) or pass --model_dir")
        need(d_bad_dir, "D_bad checkpoint", "train with --save_ema_snapshots or pass --d_bad_dir")

        # ---- step 3: autoguidance candidate pool ----
        run("[3/6] generate autoguidance pool",
            [sys.executable, SRC / "pool.py",
             "--checkpoint_dir", model_dir, "--d_bad", d_bad_dir, "--guidance_w", args.guidance_w,
             "--out_dir", POOL, "--num", args.pool_size,
             "--sampler", "heun", "--steps", args.steps, "--moment_match",
             "--gen_batch", args.gen_batch, "--decode_batch", args.decode_batch,
             "--seed", args.pool_seed, "--cache_path", CACHE])

        # ---- step 4: FID-guided selection ----
        sel = POOL / "sel.npy"
        run("[4/6] FID-guided selection",
            [sys.executable, SRC / "fidselect.py", "select",
             "--pool_feats", POOL / "feats.npy", "--k", args.select_k,
             "--swaps", args.swaps, "--out_idx", sel])

        # ---- step 5: decode selected latents -> PNG ----
        run("[5/6] decode selected latents to PNG",
            [sys.executable, SRC / "decode_sel.py",
             "--latents", POOL / "latents.pt", "--idx", sel, "--out_dir", out_dir])

        # ---- step 6: score ----
        if not args.skip_eval:
            eval_argv = [sys.executable, SRC / "eval_fid.py",
                         "--image_dir", out_dir, "--ref_dir", ref_dir,
                         "--train_dir", data_dir, "--image_size", 256]
            if args.select_k == 3000:
                eval_argv += ["--num_images", 3000]
            if not args.skip_nn:
                eval_argv += ["--nn_check"]
            run("[6/6] score (FID + memorization check)", eval_argv)

        print(f"\n[reproduce] DONE. {args.select_k} images in: {out_dir}")
    finally:
        if created_link is not None:
            created_link.unlink()
            print(f"[reproduce] removed temporary link {created_link}")


if __name__ == "__main__":
    main()
