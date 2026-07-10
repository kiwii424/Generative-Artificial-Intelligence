"""Train the from-scratch conditional EDM (pixel-space 64px) with built-in CFG.

bf16/fp16 auto-precision (+GradScaler for fp16), AdamW + warmup-cosine, hand-written
EMA, CFG dropout, inline FID+CLIP-T eval (w=1 plateau signal + CFG preview), best/last/
resume checkpoints, automatic plateau + wall-clock early-stop.

Run from scripts/:
  python train.py --run_name r1 --variant small --batch_size 256 --max_hours 13
Resume:
  python train.py --run_name r1 --resume
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

import config as C
from model import build_unet, count_params
from ema import EMA
from edm import edm_loss, generate
from data import (build_train_dataset, build_clip_text_table, clip_table_to_tensor,
                  measure_sigma_data, to01, tensor_to_pil, save_grid, default_clip_cache)
from eval_fid import FIDEvaluator
from eval_clip import CLIPTScorer


def build_eval_conditions(pairs, a2i, o2i, clip_tensor, per_pair):
    a_list, o_list, prompts = [], [], []
    for p in pairs:
        ai, oi = a2i[p["animal"]], o2i[p["object"]]
        a_list += [ai] * per_pair
        o_list += [oi] * per_pair
        prompts += [p["prompt"]] * per_pair
    a_idx = torch.tensor(a_list, dtype=torch.long)
    o_idx = torch.tensor(o_list, dtype=torch.long)
    return a_idx, o_idx, clip_tensor[a_idx, o_idx], prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--run_name", default="r1")
    ap.add_argument("--variant", default="small", choices=["base", "small", "tiny"])
    ap.add_argument("--max_steps", type=int, default=60000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--p_drop", type=float, default=0.15)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--precision", default="", help="bf16|fp16|fp32 (default auto)")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--sigma_data", type=float, default=0.0, help="0 = measure")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--eval_per_pair", type=int, default=10)
    ap.add_argument("--eval_steps", type=int, default=32)
    ap.add_argument("--eval_bs", type=int, default=250)
    ap.add_argument("--eval_w", type=float, default=3.0)
    ap.add_argument("--eval_seed", type=int, default=12345)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_hours", type=float, default=13.0)
    ap.add_argument("--patience", type=int, default=6, help="evals w/o FID(w=1) improvement")
    ap.add_argument("--min_steps", type=int, default=8000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    paths = C.Paths(args.data_root)
    C.set_seed(args.seed)
    device = C.get_device()
    precision = args.precision or C.auto_precision()
    amp_dt = C.amp_dtype(precision)
    use_amp = precision != "fp32" and device.type == "cuda"

    out_dir = paths.root / "outputs" / args.run_name
    ckpt_dir = out_dir / "checkpoints"
    samples_dir = out_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"

    animals, objects, a2i, o2i = C.label_maps(paths.train_csv)
    table = build_clip_text_table(animals, objects, device, cache_path=str(default_clip_cache(paths)))
    clip_tensor = clip_table_to_tensor(table, animals, objects, a2i, o2i)
    pairs, _ = C.generate_pairs(paths.generate_csv)

    sigma_data = args.sigma_data or measure_sigma_data(paths)

    ds = build_train_dataset(paths, table, a2i, o2i, hflip=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                    drop_last=True, persistent_workers=args.num_workers > 0,
                    pin_memory=(device.type == "cuda"))

    model = build_unet(len(animals), len(objects), args.variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.999))

    def lr_lambda(step):
        if step < args.warmup:
            return step / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.max_steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = LambdaLR(opt, lr_lambda)
    ema = EMA(model, decay=args.ema_decay)
    scaler = GradScaler("cuda", enabled=(precision == "fp16"))

    eval_a, eval_o, eval_clip, eval_prompts = build_eval_conditions(pairs, a2i, o2i, clip_tensor, args.eval_per_pair)
    fid_ev = FIDEvaluator(paths, device=device)
    clip_scorer = CLIPTScorer(device=device)

    print(f"[config] run={args.run_name} variant={args.variant} params={count_params(model)/1e6:.2f}M "
          f"precision={precision} batch={args.batch_size} sigma_data={sigma_data:.4f} device={device}\n"
          f"         n_animals={len(animals)} n_objects={len(objects)} eval_imgs={len(eval_a)} "
          f"max_steps={args.max_steps} max_hours={args.max_hours}", flush=True)

    step, best_fid, evals_since_best = 0, float("inf"), 0
    if args.resume and (ckpt_dir / "resume.pt").exists():
        ck = torch.load(ckpt_dir / "resume.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        ema.load_state_dict(ck["ema"])
        scaler.load_state_dict(ck["scaler"])
        step, best_fid = ck["step"], ck["best_fid"]
        evals_since_best = ck.get("evals_since_best", 0)
        print(f"[resume] step={step} best_fid={best_fid:.3f}", flush=True)

    cfg_meta = dict(variant=args.variant, sigma_data=sigma_data, animals=animals, objects=objects,
                    base_only=True)

    def save_ema_ckpt(path, fid=None, clipt=None):
        ema.store(model); ema.copy_to(model)
        torch.save({"model": {k: v.clone() for k, v in model.state_dict().items()},
                    "config": cfg_meta, "sigma_data": sigma_data, "step": step,
                    "fid_w1": fid, "clipt_w1": clipt, "args": vars(args)}, path)
        ema.restore(model)

    def do_eval():
        ema.store(model); ema.copy_to(model)
        model.eval()
        res = {}
        for tag, w in [("w1", 1.0), (f"w{args.eval_w:g}", args.eval_w)]:
            imgs = generate(model, sigma_data, eval_a, eval_o, eval_clip, w=w, interval=None,
                            n_steps=args.eval_steps, batch_size=args.eval_bs, device=device,
                            seed=args.eval_seed)
            fid = fid_ev.fid_from_tensor(to01(imgs))
            ct, _ = clip_scorer.score_pils([tensor_to_pil(x) for x in imgs], eval_prompts)
            res[tag] = (fid, ct, imgs)
        grid_imgs = res["w1"][2][:64]
        save_grid(grid_imgs, samples_dir / f"step{step:06d}.png", nrow=8)
        ema.restore(model); model.train()
        return res

    log_f = open(log_path, "a")
    t0 = time.time()
    t_win = time.time()
    model.train()
    stop = False
    while step < args.max_steps and not stop:
        for img, a, o, clip in dl:
            img = img.to(device, non_blocking=True)
            a = a.to(device, non_blocking=True)
            o = o.to(device, non_blocking=True)
            clip = clip.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=amp_dt, enabled=use_amp):
                loss, _, _ = edm_loss(model, img, sigma_data, clip, a, o, p_drop=args.p_drop)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            step += 1

            if step % 50 == 0:
                dt = time.time() - t_win
                ips = 50 * args.batch_size / dt
                t_win = time.time()
                rec = {"t": "train", "step": step, "loss": round(loss.item(), 4),
                       "lr": round(sched.get_last_lr()[0], 6), "grad_norm": round(gn, 3),
                       "img_s": round(ips, 1), "h": round((time.time() - t0) / 3600, 3)}
                print(f"step {step} loss {rec['loss']} lr {rec['lr']} gn {rec['grad_norm']} "
                      f"{rec['img_s']} img/s best_fid {best_fid:.2f}", flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()

            if step % args.eval_every == 0:
                res = do_eval()
                f1, c1, _ = res["w1"]
                fw, cw, _ = res[f"w{args.eval_w:g}"]
                rec = {"t": "eval", "step": step, "fid_w1": round(f1, 3), "clipt_w1": round(c1, 4),
                       f"fid_w{args.eval_w:g}": round(fw, 3), f"clipt_w{args.eval_w:g}": round(cw, 4),
                       "h": round((time.time() - t0) / 3600, 3)}
                print(f"[eval {step}] w1: FID {f1:.2f} CLIP-T {c1:.4f} | "
                      f"w{args.eval_w:g}: FID {fw:.2f} CLIP-T {cw:.4f}", flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                save_ema_ckpt(ckpt_dir / "last_ema.pt", f1, c1)
                if f1 < best_fid:
                    best_fid = f1
                    evals_since_best = 0
                    save_ema_ckpt(ckpt_dir / "best_ema.pt", f1, c1)
                else:
                    evals_since_best += 1

            if step % args.save_every == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "ema": ema.state_dict(),
                            "scaler": scaler.state_dict(), "step": step, "best_fid": best_fid,
                            "evals_since_best": evals_since_best}, ckpt_dir / "resume.pt")

            if (time.time() - t0) / 3600 > args.max_hours:
                print(f"[stop] wall-clock {args.max_hours}h reached at step {step}", flush=True)
                stop = True
            if step >= args.min_steps and evals_since_best >= args.patience:
                print(f"[stop] FID(w=1) plateau: {evals_since_best} evals w/o improvement", flush=True)
                stop = True
            if step >= args.max_steps or stop:
                break

    # final
    res = do_eval()
    f1, c1, _ = res["w1"]
    save_ema_ckpt(ckpt_dir / "last_ema.pt", f1, c1)
    if f1 < best_fid:
        save_ema_ckpt(ckpt_dir / "best_ema.pt", f1, c1)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "ema": ema.state_dict(), "scaler": scaler.state_dict(), "step": step,
                "best_fid": min(best_fid, f1), "evals_since_best": evals_since_best},
               ckpt_dir / "resume.pt")
    print(f"[done] step={step} best_fid(w1)={min(best_fid, f1):.3f} -> {ckpt_dir/'best_ema.pt'}", flush=True)
    log_f.close()


if __name__ == "__main__":
    main()
