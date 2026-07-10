"""Phase 1 training: latent DDPM with EMA, min-SNR-gamma loss, cosine LR, FID-based
checkpoint selection, and crash-safe resume.

Smoke test (local, MPS/CPU, ~5 min):
    python dataset.py --limit 64 --cache_path ../outputs/latent_cache_smoke.pt
    python train.py --smoke

Full run (single GPU):
    python dataset.py
    python train.py --run_name p1_base --max_steps 80000
    # resume after crash/disconnect:
    python train.py --run_name p1_base --max_steps 80000 --resume
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler, UNet2DModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import DEFAULT_CACHE_PATH, PROJECT_ROOT, ImageDataset, LatentDataset
from logutil import MetricsLogger, WindowStats
from model import VAE_SCALING_FACTOR, build_unet
from sample import decode_latents, generate_latents, make_scheduler

# timestep buckets for per-noise-level loss monitoring (t in [0,1000))
N_BUCKETS = 5
BUCKET_LABELS = [f"t∈[{i*200},{(i+1)*200})" for i in range(N_BUCKETS)]


class TrainState:
    """Registered with accelerate checkpointing so resume restores step & best FID."""

    def __init__(self):
        self.global_step = 0
        self.best_fid = float("inf")

    def state_dict(self):
        return {"global_step": self.global_step, "best_fid": self.best_fid}

    def load_state_dict(self, sd):
        self.global_step = sd["global_step"]
        self.best_fid = sd["best_fid"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="p1_base")
    p.add_argument("--variant", default="base", choices=["base", "large", "tiny"])
    p.add_argument("--max_steps", type=int, default=80000)
    p.add_argument("--batch_size", type=int, default=64, help="per-device micro batch")
    p.add_argument("--grad_accum", type=int, default=2, help="effective batch = batch_size * grad_accum")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--min_snr_gamma", type=float, default=5.0, help="<=0 disables min-SNR weighting")
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--mixed_precision", default=None, choices=[None, "no", "bf16", "fp16"],
                   help="default: bf16 on CUDA, no otherwise")
    p.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--online_vae", action="store_true", help="encode pixels through VAE per step (slow fallback)")
    p.add_argument("--image_dir", default=str(PROJECT_ROOT / "public_data" / "images"))
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--eval_n", type=int, default=2048, help="images per FID screen")
    p.add_argument("--eval_scheduler", default="dpm++")
    p.add_argument("--eval_steps", type=int, default=30)
    p.add_argument("--save_every", type=int, default=10000, help="extra step-numbered EMA snapshots")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny everything, local MPS/CPU pipeline check")
    args = p.parse_args()

    if args.smoke:
        args.run_name = "smoke"
        args.variant = "tiny"
        args.max_steps = 200
        args.batch_size = 8
        args.grad_accum = 1
        args.warmup_steps = 10
        args.eval_every = 100
        args.eval_n = 16
        args.eval_steps = 10
        args.save_every = 100
        args.log_every = 20
        args.num_workers = 0
        args.cache_path = str(PROJECT_ROOT / "outputs" / "latent_cache_smoke.pt")
    if args.mixed_precision is None:
        args.mixed_precision = "bf16" if torch.cuda.is_available() else "no"
    return args


@torch.no_grad()
def run_eval(args, accelerator, unet, ema, vae, evaluator, state, out_dir, mlog):
    """Swap in EMA weights -> sample -> FID vs public ref -> keep best checkpoint."""
    import time as _time
    t0 = _time.time()
    unwrapped = accelerator.unwrap_model(unet)
    ema.store(unwrapped.parameters())
    ema.copy_to(unwrapped.parameters())
    unwrapped.eval()

    scheduler = make_scheduler(args.eval_scheduler)
    generator = torch.Generator().manual_seed(1234)  # fixed seed: comparable across evals
    latents = generate_latents(unwrapped, scheduler, args.eval_steps, args.eval_n,
                               args.batch_size, accelerator.device, generator, progress=False)
    images = decode_latents(vae, latents, batch_size=16)

    fid = evaluator.fid_from_tensor(images)
    accelerator.log({"fid": fid}, step=state.global_step)
    # gen latent stats: std should sit near 1.0 - drift signals scaling/precond bugs
    mlog.log("eval", state.global_step, fid=fid,
             best_fid=min(state.best_fid, fid),
             lat_std=latents.std().item(), lat_mean=latents.mean().item(),
             eval_s=round(_time.time() - t0, 1))

    # visual monitor grid
    grid_dir = out_dir / "samples"
    grid_dir.mkdir(parents=True, exist_ok=True)
    save_image(images[:16], grid_dir / f"step{state.global_step:06d}_fid{fid:.1f}.png", nrow=4)

    is_best = fid < state.best_fid
    if is_best:
        state.best_fid = fid
        best_dir = out_dir / "checkpoints" / "best_ema"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        unwrapped.save_pretrained(best_dir)
        (best_dir / "fid.json").write_text(json.dumps(
            {"step": state.global_step, "fid": fid,
             "eval_scheduler": args.eval_scheduler, "eval_steps": args.eval_steps, "eval_n": args.eval_n}))

    ema.restore(unwrapped.parameters())
    unwrapped.train()
    mlog.dashboard(title=f"{args.run_name}  best FID {min(state.best_fid, fid):.2f}")
    return fid, is_best


def save_ema_snapshot(accelerator, unet, ema, path):
    unwrapped = accelerator.unwrap_model(unet)
    ema.store(unwrapped.parameters())
    ema.copy_to(unwrapped.parameters())
    unwrapped.save_pretrained(path)
    ema.restore(unwrapped.parameters())


def main():
    args = parse_args()
    out_dir = PROJECT_ROOT / "outputs" / args.run_name
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.grad_accum,
        log_with="tensorboard",
        project_config=ProjectConfiguration(project_dir=str(out_dir), logging_dir=str(out_dir / "logs")),
    )
    set_seed(args.seed)
    mlog = MetricsLogger(out_dir, bucket_labels=BUCKET_LABELS)
    if accelerator.is_main_process:
        accelerator.init_trackers(args.run_name)
        (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # Model / optimizer
    unet = build_unet(args.variant)
    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in unet.parameters())
        accelerator.print(f"[config] variant={args.variant} params={n_params/1e6:.1f}M "
                          f"eff_batch={args.batch_size * args.grad_accum * accelerator.num_processes} "
                          f"max_steps={args.max_steps} mp={args.mixed_precision} "
                          f"min_snr_gamma={args.min_snr_gamma} device={accelerator.device}")
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                    beta_schedule="scaled_linear", clip_sample=False)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)

    # Data
    vae = None
    if args.online_vae:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(accelerator.device)
        vae.requires_grad_(False)
        dataset = ImageDataset(args.image_dir, hflip=True)
    else:
        dataset = LatentDataset(args.cache_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, drop_last=True,
                            persistent_workers=args.num_workers > 0)

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)

    # EMA tracks the unwrapped fp32 weights; sampling/eval ALWAYS uses EMA
    ema = EMAModel(accelerator.unwrap_model(unet).parameters(), decay=args.ema_decay,
                   use_ema_warmup=True, model_cls=UNet2DModel,
                   model_config=accelerator.unwrap_model(unet).config)
    ema.to(accelerator.device)
    state = TrainState()
    accelerator.register_for_checkpointing(ema, state)

    if args.resume:
        accelerator.load_state(str(ckpt_dir / "resume_state"))
        accelerator.print(f"Resumed at step {state.global_step}, best FID {state.best_fid:.2f}")

    # Eval harness (main process only)
    evaluator = None
    if accelerator.is_main_process:
        from eval_fid import FIDEvaluator
        evaluator = FIDEvaluator(device=accelerator.device)
        if vae is None:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(accelerator.device)
            vae.requires_grad_(False)

    # min-SNR weights precomputed for all 1000 timesteps
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(accelerator.device)
    snr = alphas_cumprod / (1.0 - alphas_cumprod)
    if args.min_snr_gamma > 0:
        loss_weight = snr.clamp(max=args.min_snr_gamma) / snr
    else:
        loss_weight = torch.ones_like(snr)

    # Training loop
    unet.train()
    win = WindowStats(N_BUCKETS)
    grad_norm = float("nan")
    pbar = tqdm(total=args.max_steps, initial=state.global_step, desc="Training",
                disable=not accelerator.is_main_process, ncols=0)
    while state.global_step < args.max_steps:
        for batch in dataloader:
            if state.global_step >= args.max_steps:
                break
            with accelerator.accumulate(unet):
                if args.online_vae:
                    with torch.no_grad():
                        latents = vae.encode(batch).latent_dist.sample() * VAE_SCALING_FACTOR
                else:
                    latents = batch  # already scaled by dataset

                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                          (latents.shape[0],), device=latents.device)
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                pred = unet(noisy, timesteps).sample

                mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
                per_sample = loss_weight[timesteps] * mse
                loss = per_sample.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(unet.parameters(), 1.0).item()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            win.add(per_sample.detach(), timesteps * N_BUCKETS // 1000)
            if not accelerator.sync_gradients:
                continue
            # once per effective (optimizer) step
            ema.step(accelerator.unwrap_model(unet).parameters())
            state.global_step += 1
            pbar.update(1)

            if state.global_step % args.log_every == 0:
                logs = win.summary()
                logs.update(lr=lr_scheduler.get_last_lr()[0], grad_norm=grad_norm)
                win.reset()
                accelerator.log({"loss": logs["loss"], "lr": logs["lr"]}, step=state.global_step)
                if accelerator.is_main_process:
                    mlog.log("train", state.global_step, **logs)
                pbar.set_postfix(loss=f"{logs['loss']:.4f}", lr=f"{logs['lr']:.1e}",
                                 gn=f"{grad_norm:.2f}", best_fid=f"{state.best_fid:.1f}")

            if state.global_step % args.eval_every == 0 and accelerator.is_main_process:
                fid, is_best = run_eval(args, accelerator, unet, ema, vae, evaluator, state, out_dir, mlog)
                accelerator.print(f"\n[step {state.global_step}] FID={fid:.2f}"
                                  f"{'  ** new best **' if is_best else f'  (best {state.best_fid:.2f})'}")

            if state.global_step % args.save_every == 0:
                if accelerator.is_main_process:
                    save_ema_snapshot(accelerator, unet, ema, ckpt_dir / f"ema_{state.global_step:06d}")
                accelerator.save_state(str(ckpt_dir / "resume_state"))
    pbar.close()

    if accelerator.is_main_process:
        save_ema_snapshot(accelerator, unet, ema, ckpt_dir / "ema_final")
        accelerator.unwrap_model(unet).save_pretrained(ckpt_dir / "raw_final")
        accelerator.print(f"Done. Best FID {state.best_fid:.2f} -> {ckpt_dir / 'best_ema'}")
    accelerator.save_state(str(ckpt_dir / "resume_state"))
    accelerator.end_training()


if __name__ == "__main__":
    main()
