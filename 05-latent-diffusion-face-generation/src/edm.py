"""Phase 2: EDM-style latent diffusion (Karras et al. 2022) on scaled VAE latents.

Preconditioning (sigma_data measured from data, expect ~1.0 for scaled SD latents):
    c_skip  = sd^2 / (s^2 + sd^2)
    c_out   = s*sd / sqrt(s^2 + sd^2)
    c_in    = 1 / sqrt(s^2 + sd^2)
    c_noise = 0.25 * ln(s)
    D(x; s) = c_skip*x + c_out * UNet(c_in*x, c_noise)
    loss    = lambda(s) * ||D(x+s*n; s) - x||^2,  lambda = (s^2+sd^2)/(s*sd)^2
Training sigma: ln(s) ~ N(P_mean=-1.2, P_std=1.2), clipped to [0.002, 80].
Sampling: Karras rho=7 schedule + Heun 2nd order. We implement D() and Heun
ourselves so train/sample preconditioning is ONE code path (no scheduler mismatch).

MANDATORY before full training:  python edm.py sanity
(overfits one batch; must reconstruct it nearly losslessly, else the
preconditioning is wrong and full training would silently fail)

Train:   python edm.py train --run_name p2_edm --max_steps 80000
Sample:  python edm.py sample --checkpoint_dir ../outputs/p2_edm/checkpoints/best_ema \
             --output_dir ../results --steps 40 --num_samples 3000
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import UNet2DModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import DEFAULT_CACHE_PATH, PROJECT_ROOT, LatentDataset
from logutil import MetricsLogger, WindowStats
from model import build_unet
from sample import decode_latents, save_images

SIGMA_MIN, SIGMA_MAX = 0.002, 80.0
P_MEAN, P_STD = -1.2, 1.2
RHO = 7.0


# Preconditioning: the one code path shared by train and sample

def edm_precond(unet, x, sigma, sigma_data):
    """D(x; sigma). x: (B,C,H,W), sigma: (B,) on same device."""
    s = sigma.view(-1, 1, 1, 1)
    sd = sigma_data
    c_skip = sd ** 2 / (s ** 2 + sd ** 2)
    c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
    c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
    c_noise = 0.25 * torch.log(sigma)  # (B,), fed as UNet "timestep"
    F_x = unet(c_in * x, c_noise).sample
    return c_skip * x + c_out * F_x


def edm_loss(unet, latents, sigma_data, generator=None, log_uniform_sigma=False,
             return_detail=False):
    """Per-batch EDM training loss.

    log_uniform_sigma: full [SIGMA_MIN, SIGMA_MAX] coverage - used by the sanity
    check only (the lognormal draws almost never see sigma > 5).
    return_detail: also return (sigma, weighted per-sample loss) for monitoring."""
    b = latents.shape[0]
    if log_uniform_sigma:
        u = torch.rand(b, device=latents.device, generator=generator)
        ln_sigma = math.log(SIGMA_MIN) + u * (math.log(SIGMA_MAX) - math.log(SIGMA_MIN))
    else:
        ln_sigma = P_MEAN + P_STD * torch.randn(b, device=latents.device, generator=generator)
    sigma = ln_sigma.exp().clamp(SIGMA_MIN, SIGMA_MAX)
    noise = torch.randn_like(latents)
    noisy = latents + sigma.view(-1, 1, 1, 1) * noise
    denoised = edm_precond(unet, noisy, sigma, sigma_data)
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    per_sample = F.mse_loss(denoised.float(), latents.float(), reduction="none").mean(dim=(1, 2, 3))
    weighted = weight * per_sample
    if return_detail:
        return weighted.mean(), sigma.detach(), weighted.detach()
    return weighted.mean()


# sigma buckets for per-noise-level loss monitoring (log-spaced edges)
SIGMA_BUCKET_EDGES = torch.tensor([0.1, 0.5, 2.0, 10.0])
SIGMA_BUCKET_LABELS = ["σ<0.1", "σ∈[0.1,0.5)", "σ∈[0.5,2)", "σ∈[2,10)", "σ≥10"]


def karras_sigmas(n, device, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN):
    # float64 on CPU (MPS has no float64), then float32 on target device
    i = torch.arange(n, dtype=torch.float64)
    sig = (sigma_max ** (1 / RHO) + i / (n - 1) * (sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    return torch.cat([sig, torch.zeros(1)]).float().to(device)  # append sigma_N = 0


@torch.no_grad()
def heun_sample(unet, sigma_data, num_steps, num_samples, batch_size, device,
                latent_shape=(4, 32, 32), generator=None, progress=True,
                sigma_max=SIGMA_MAX, x_init=None, denoise_fn=None):
    """Heun 2nd-order deterministic sampler. Returns scaled latents (training space).
    x_init: start from given latents already at noise level sigma_max (reconstruction
    mode for the sanity check) instead of pure noise.
    denoise_fn(x, sigma)->D(x;sigma): override the model (analytic sanity check)."""
    if denoise_fn is None:
        unet.eval()
        denoise_fn = lambda x, sig: edm_precond(unet, x, sig, sigma_data)
    sigmas = karras_sigmas(num_steps, device, sigma_max=sigma_max)
    out, done = [], 0
    pbar = tqdm(total=num_samples, desc="EDM Heun sampling", disable=not progress, ncols=0)
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        if x_init is not None:
            x = x_init[done:done + bs].to(device)
        else:
            x = torch.randn((bs, *latent_shape), generator=generator).to(device) * sigmas[0]
        for i in range(num_steps):
            s_i, s_n = sigmas[i], sigmas[i + 1]
            sig = s_i.expand(bs)
            d = (x - denoise_fn(x, sig)) / s_i
            x_next = x + (s_n - s_i) * d
            if s_n > 0:  # 2nd-order correction
                sig_n = s_n.expand(bs)
                d2 = (x_next - denoise_fn(x_next, sig_n)) / s_n
                x_next = x + (s_n - s_i) * (d + d2) / 2
            x = x_next
        out.append(x.cpu())
        done += bs
        pbar.update(bs)
    pbar.close()
    return torch.cat(out)


def make_denoise(unet, sigma_data, unet_bad=None, guidance_w=0.0):
    """Denoiser closure; if unet_bad+w given, applies autoguidance (E8):
    D = D_main + w*(D_main - D_bad).  D_bad must be a WORSE version of the SAME model."""
    unet.eval()
    if unet_bad is None or guidance_w == 0.0:
        return lambda x, sig: edm_precond(unet, x, sig, sigma_data)
    unet_bad.eval()

    def guided(x, sig):
        d_main = edm_precond(unet, x, sig, sigma_data)
        d_bad = edm_precond(unet_bad, x, sig, sigma_data)
        return d_main + guidance_w * (d_main - d_bad)
    return guided


@torch.no_grad()
def stochastic_sample(denoise_fn, sigma_data, num_steps, num_samples, batch_size, device,
                      latent_shape=(4, 32, 32), generator=None, progress=True,
                      sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN,
                      s_churn=0.0, s_min=0.0, s_max=float("inf"), s_noise=1.0):
    """Karras stochastic sampler (EDM Alg. 2): Heun + per-step noise churn (E5)."""
    sigmas = karras_sigmas(num_steps, device, sigma_max=sigma_max, sigma_min=sigma_min)
    gamma_base = min(s_churn / num_steps, 2 ** 0.5 - 1)
    out, done = [], 0
    pbar = tqdm(total=num_samples, desc="EDM stochastic sampling", disable=not progress, ncols=0)
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        x = torch.randn((bs, *latent_shape), generator=generator).to(device) * sigmas[0]
        for i in range(num_steps):
            s_i, s_n = sigmas[i], sigmas[i + 1]
            gamma = gamma_base if (s_min <= s_i <= s_max) else 0.0
            s_hat = s_i * (1 + gamma)
            if gamma > 0:
                eps = s_noise * torch.randn(x.shape, generator=generator).to(device)
                x = x + (s_hat ** 2 - s_i ** 2).clamp(min=0).sqrt() * eps
            sig = s_hat.expand(bs)
            d = (x - denoise_fn(x, sig)) / s_hat
            x_next = x + (s_n - s_hat) * d
            if s_n > 0:
                d2 = (x_next - denoise_fn(x_next, s_n.expand(bs))) / s_n
                x_next = x + (s_n - s_hat) * (d + d2) / 2
            x = x_next
        out.append(x.cpu())
        done += bs
        pbar.update(bs)
    pbar.close()
    return torch.cat(out)


def real_latent_moments(cache_path):
    """Per-channel mean/std of real SCALED latents (E9 moment matching target)."""
    ds = LatentDataset(cache_path)
    xs = torch.stack([ds[i] for i in range(0, len(ds), max(1, len(ds) // 4096))])  # (M,4,32,32)
    mean = xs.mean(dim=(0, 2, 3))   # (4,)
    std = xs.std(dim=(0, 2, 3))
    return mean, std


def apply_moment_match(latents, gen_mean, gen_std, real_mean, real_std):
    """Per-channel affine: rescale generated latents to real per-channel mean/std (E9)."""
    gm = gen_mean.view(1, -1, 1, 1); gs = gen_std.view(1, -1, 1, 1)
    rm = real_mean.view(1, -1, 1, 1); rs = real_std.view(1, -1, 1, 1)
    return (latents - gm) / (gs + 1e-8) * rs + rm


def heun_sample_fn(denoise_fn, num_steps, num_samples, batch_size, device,
                   latent_shape=(4, 32, 32), generator=None, progress=True,
                   sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN):
    """Heun sampler taking a denoise_fn (so autoguidance plugs in)."""
    sigmas = karras_sigmas(num_steps, device, sigma_max=sigma_max, sigma_min=sigma_min)
    out, done = [], 0
    pbar = tqdm(total=num_samples, desc="EDM Heun sampling", disable=not progress, ncols=0)
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        x = torch.randn((bs, *latent_shape), generator=generator).to(device) * sigmas[0]
        for i in range(num_steps):
            s_i, s_n = sigmas[i], sigmas[i + 1]
            d = (x - denoise_fn(x, s_i.expand(bs))) / s_i
            x_next = x + (s_n - s_i) * d
            if s_n > 0:
                d2 = (x_next - denoise_fn(x_next, s_n.expand(bs))) / s_n
                x_next = x + (s_n - s_i) * (d + d2) / 2
            x = x_next
        out.append(x.cpu())
        done += bs
        pbar.update(bs)
    pbar.close()
    return torch.cat(out)


def measure_sigma_data(cache_path):
    """std of scaled latents over the cache (expect ~1.0 for SD-scaled latents)."""
    ds = LatentDataset(cache_path)
    samples = torch.stack([ds[i] for i in range(0, len(ds), max(1, len(ds) // 2048))])
    sd = samples.std().item()
    print(f"Measured sigma_data = {sd:.4f} (expect ~1.0)")
    return sd


# Training

def train(args):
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

    sigma_data = args.sigma_data or measure_sigma_data(args.cache_path)
    mlog = MetricsLogger(out_dir, bucket_labels=SIGMA_BUCKET_LABELS)
    if accelerator.is_main_process:
        accelerator.init_trackers(args.run_name)
        (out_dir / "args.json").write_text(json.dumps({**vars(args), "sigma_data": sigma_data}, indent=2))

    unet = build_unet(args.variant)
    if getattr(args, "init_from", None):
        # warm restart: load weights from an existing UNet checkpoint (fresh
        # optimizer + new cosine schedule from args.lr; step counter resets)
        src = UNet2DModel.from_pretrained(args.init_from)
        unet.load_state_dict(src.state_dict())
        accelerator.print(f"[init_from] loaded weights from {args.init_from}")
    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in unet.parameters())
        accelerator.print(f"[config] variant={args.variant} params={n_params/1e6:.1f}M "
                          f"eff_batch={args.batch_size * args.grad_accum * accelerator.num_processes} "
                          f"max_steps={args.max_steps} sigma_data={sigma_data:.4f} "
                          f"mp={args.mixed_precision} device={accelerator.device}")
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    dataset = LatentDataset(args.cache_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, drop_last=True,
                            persistent_workers=args.num_workers > 0)
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)

    ema = EMAModel(accelerator.unwrap_model(unet).parameters(), decay=args.ema_decay,
                   use_ema_warmup=True, model_cls=UNet2DModel,
                   model_config=accelerator.unwrap_model(unet).config)
    ema.to(accelerator.device)

    from train import TrainState  # reuse resume-able state
    state = TrainState()
    accelerator.register_for_checkpointing(ema, state)
    if args.resume:
        accelerator.load_state(str(ckpt_dir / "resume_state"))
        accelerator.print(f"Resumed at step {state.global_step}, best FID {state.best_fid:.2f}")

    evaluator, vae = None, None
    if accelerator.is_main_process:
        from diffusers import AutoencoderKL
        from eval_fid import FIDEvaluator
        evaluator = FIDEvaluator(device=accelerator.device)
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(accelerator.device)
        vae.requires_grad_(False)

    unet.train()
    win = WindowStats(len(SIGMA_BUCKET_LABELS))
    bucket_edges = SIGMA_BUCKET_EDGES.to(accelerator.device)
    grad_norm = float("nan")
    pbar = tqdm(total=args.max_steps, initial=state.global_step, desc="EDM training",
                disable=not accelerator.is_main_process, ncols=0)
    while state.global_step < args.max_steps:
        for latents in dataloader:
            if state.global_step >= args.max_steps:
                break
            with accelerator.accumulate(unet):
                loss, sigma, per_sample = edm_loss(unet, latents, sigma_data, return_detail=True)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(unet.parameters(), 1.0).item()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            win.add(per_sample, torch.bucketize(sigma, bucket_edges))
            if not accelerator.sync_gradients:
                continue
            ema.step(accelerator.unwrap_model(unet).parameters())
            state.global_step += 1
            pbar.update(1)

            if state.global_step % 50 == 0:
                logs = win.summary()
                logs.update(lr=lr_scheduler.get_last_lr()[0], grad_norm=grad_norm)
                win.reset()
                accelerator.log({"loss": logs["loss"], "lr": logs["lr"]}, step=state.global_step)
                if accelerator.is_main_process:
                    mlog.log("train", state.global_step, **logs)
                pbar.set_postfix(loss=f"{logs['loss']:.4f}", lr=f"{logs['lr']:.1e}",
                                 gn=f"{grad_norm:.2f}", best_fid=f"{state.best_fid:.1f}")

            if state.global_step % args.eval_every == 0 and accelerator.is_main_process:
                import time as _time
                t0 = _time.time()
                unwrapped = accelerator.unwrap_model(unet)
                ema.store(unwrapped.parameters())
                ema.copy_to(unwrapped.parameters())
                gen = torch.Generator().manual_seed(1234)
                lat = heun_sample(unwrapped, sigma_data, args.eval_heun_steps, args.eval_n,
                                  args.batch_size, accelerator.device, generator=gen, progress=False)
                images = decode_latents(vae, lat, batch_size=16)
                fid = evaluator.fid_from_tensor(images)
                accelerator.log({"fid": fid}, step=state.global_step)
                mlog.log("eval", state.global_step, fid=fid,
                         best_fid=min(state.best_fid, fid),
                         lat_std=lat.std().item(), lat_mean=lat.mean().item(),
                         eval_s=round(_time.time() - t0, 1))
                (out_dir / "samples").mkdir(exist_ok=True)
                save_image(images[:16], out_dir / "samples" / f"step{state.global_step:06d}_fid{fid:.1f}.png", nrow=4)
                if fid < state.best_fid:
                    state.best_fid = fid
                    best_dir = ckpt_dir / "best_ema"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    unwrapped.save_pretrained(best_dir)
                    (best_dir / "fid.json").write_text(json.dumps(
                        {"step": state.global_step, "fid": fid, "sigma_data": sigma_data,
                         "eval_heun_steps": args.eval_heun_steps, "eval_n": args.eval_n}))
                ema.restore(unwrapped.parameters())
                unwrapped.train()
                mlog.dashboard(title=f"{args.run_name}  best FID {state.best_fid:.2f}")
                accelerator.print(f"\n[step {state.global_step}] FID={fid:.2f} (best {state.best_fid:.2f})")

            if state.global_step % args.save_every == 0:
                accelerator.save_state(str(ckpt_dir / "resume_state"))
                # E8/E12: periodic EMA snapshots (clean D_bad = early snapshot of SAME run)
                if args.save_ema_snapshots and accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(unet)
                    ema.store(unwrapped.parameters()); ema.copy_to(unwrapped.parameters())
                    snap = ckpt_dir / "snapshots" / f"ema_{state.global_step:06d}"
                    unwrapped.save_pretrained(snap)
                    (snap / "fid.json").write_text(json.dumps(
                        {"step": state.global_step, "sigma_data": sigma_data}))
                    ema.restore(unwrapped.parameters())
    pbar.close()
    accelerator.save_state(str(ckpt_dir / "resume_state"))
    if accelerator.is_main_process:
        accelerator.print(f"Done. Best FID {state.best_fid:.2f} -> {ckpt_dir / 'best_ema'}")
    accelerator.end_training()


# Single-batch overfit sanity check

def sanity(args):
    """Overfit ONE batch; verifies train & sample share correct preconditioning.

    Pass criteria (what broken preconditioning actually looks like):
    0. SAMPLER (analytic): with the closed-form Bayes-optimal denoiser
       D*(x;s) = sum_j y_j softmax(-|x-y_j|^2 / 2s^2) plugged into the SAME Heun
       loop, from-noise samples must land exactly on the training latents.
       Zero training involved -> isolates sampler/schedule bugs from model quality.
    1. Low/mid sigma (<=1): rel_mse << 1 - info is recoverable, model must recover it.
    2. High sigma: rel_mse ~ 1 is CORRECT (input is pure noise; the Bayes-optimal
       output is the batch mean). Explosion (>>1) means c_in/c_out/c_skip are wrong.
    3. Trained model: ODE reconstruction from sigma=2 + from-noise NN distance
       (gated at full scale; tiny smoke model is report-only)."""
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ds = LatentDataset(args.cache_path)
    batch = torch.stack([ds[i] for i in range(4)]).to(device)
    sigma_data = batch.std().item()
    print(f"sigma_data (this batch) = {sigma_data:.4f}")

    # 0) analytic sampler check - no model, pure math
    def analytic_denoiser(x, sigma):
        d2 = ((x.unsqueeze(1) - batch.unsqueeze(0)) ** 2).sum(dim=(2, 3, 4))  # (B,N)
        w = torch.softmax(-d2 / (2 * sigma.view(-1, 1) ** 2), dim=1)
        return torch.einsum("bn,nchw->bchw", w, batch)

    lat = heun_sample(None, sigma_data, 40, 8, 8, device, denoise_fn=analytic_denoiser,
                      generator=torch.Generator().manual_seed(0), progress=False)
    d = ((lat.to(device).unsqueeze(1) - batch.unsqueeze(0)) ** 2).mean(dim=(2, 3, 4))
    rel_analytic = (d.min(dim=1).values / batch.var()).cpu()
    analytic_ok = bool((rel_analytic < 0.01).all())
    print(f"[0] analytic-denoiser sampling, NN rel dist (must be ~0): "
          f"{[f'{v:.4f}' for v in rel_analytic.tolist()]}  "
          f"[{'OK' if analytic_ok else 'BAD - Heun sampler/schedule is wrong'}]")
    ok = analytic_ok

    unet = build_unet("tiny" if args.smoke else "base").to(device)
    # mirror real-training hygiene: modest lr + grad clip (a 107M model with constant
    # 3e-4 and no clip DIVERGES on 4 images past ~2k steps - an optimizer artifact,
    # not a preconditioning issue, so the crude loop gave a false negative)
    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr)
    steps = 800 if args.smoke else args.steps
    pbar = tqdm(range(steps), desc="Overfitting one batch", ncols=0)
    for _ in pbar:
        # log-uniform sigma: full coverage so the from-noise sampling test is meaningful
        loss = edm_loss(unet, batch, sigma_data, log_uniform_sigma=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    # 1)+2) denoising accuracy across sigmas
    unet.eval()
    print("relative denoising error (MSE/var): low sigma -> ~0, high sigma -> ~1 (mean collapse)")
    with torch.no_grad():
        for s in [0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 80.0]:
            sig = torch.full((batch.shape[0],), s, device=device)
            noisy = batch + sig.view(-1, 1, 1, 1) * torch.randn_like(batch)
            rec = edm_precond(unet, noisy, sig, sigma_data)
            rel = (F.mse_loss(rec, batch) / batch.var()).item()
            bound = 0.5 if s <= 1.0 else 1.5  # high sigma: only explosion is a failure
            flag = "OK " if rel < bound else "BAD"
            ok &= rel < bound
            print(f"  sigma={s:6.2f}  rel_mse={rel:.4f}  [{flag}] (bound {bound})")

    # 3a) DECISIVE: reconstruction - re-noise training latents at sigma=2, run the
    # exact Heun sampler from there; consistent precond+sampler must recover them.
    s_start = 2.0
    noised = batch + s_start * torch.randn_like(batch)
    rec = heun_sample(unet, sigma_data, 20, batch.shape[0], batch.shape[0], device,
                      sigma_max=s_start, x_init=noised, progress=False).to(device)
    rel_rec = (((rec - batch) ** 2).mean(dim=(1, 2, 3)) / batch.var()).cpu()
    print(f"reconstruction from sigma={s_start} rel dist: {[f'{v:.3f}' for v in rel_rec.tolist()]}")
    if not args.smoke:  # tiny smoke model is too weak to gate on this
        ok &= bool((rel_rec < 0.1).all())

    # 3b) from-noise sampling, REPORT-ONLY: starting from pure noise, the Heun ODE
    # follows a deterministic trajectory to *a* mode of the learned score; with only
    # 4 training points it won't coincide with one unless the model is a perfect
    # delta-mixture, so "< x" is not a fair correctness bar. The analytic test (0)
    # already proves sampler/preconditioning; this is just eyeballed via the grid.
    lat = heun_sample(unet, sigma_data, 30, 8, 8, device,
                      generator=torch.Generator().manual_seed(0))
    lat_dev = lat.to(device)
    d = ((lat_dev.unsqueeze(1) - batch.unsqueeze(0)) ** 2).mean(dim=(2, 3, 4))  # (8,4)
    rel_nn = (d.min(dim=1).values / batch.var()).cpu()
    print(f"from-noise sample->train nearest rel dist (report-only): "
          f"{[f'{v:.3f}' for v in rel_nn.tolist()]}")

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.requires_grad_(False)
    imgs = decode_latents(vae, lat, batch_size=4)
    ref = decode_latents(vae, batch.cpu(), batch_size=4)
    out = PROJECT_ROOT / "outputs" / "edm_sanity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([ref, imgs]), out, nrow=4)
    print(f"Saved [top: training batch | bottom: samples] -> {out}")
    print("SANITY", "PASSED - preconditioning consistent." if ok else
          "FAILED - train/sample preconditioning mismatch, DO NOT run full training.")


# Sampling CLI

def sample(args):
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    unet = UNet2DModel.from_pretrained(args.checkpoint_dir).to(device)
    unet.requires_grad_(False)
    meta = json.loads((Path(args.checkpoint_dir) / "fid.json").read_text())
    sigma_data = args.sigma_data or meta["sigma_data"]

    start, end, seed = 0, args.num_samples, args.seed
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        per = (args.num_samples + n - 1) // n
        start, end = i * per, min((i + 1) * per, args.num_samples)
        seed = args.seed + 1000 * i
        print(f"Shard {i}/{n}: indices [{start}, {end})")

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.requires_grad_(False)

    # optional autoguidance (E8): D_bad = a worse version of the SAME model
    unet_bad = None
    if getattr(args, "d_bad", None) and args.guidance_w != 0.0:
        unet_bad = UNet2DModel.from_pretrained(args.d_bad).to(device)
        unet_bad.requires_grad_(False)
        print(f"[autoguidance] w={args.guidance_w} D_bad={args.d_bad}")
    denoise_fn = make_denoise(unet, sigma_data, unet_bad, args.guidance_w)

    gen = torch.Generator().manual_seed(seed)
    smin = args.sigma_min if args.sigma_min else SIGMA_MIN
    smax = args.sigma_max if args.sigma_max else SIGMA_MAX
    if args.sampler == "stochastic":
        lat = stochastic_sample(denoise_fn, sigma_data, args.steps, end - start, args.batch_size,
                                device, generator=gen, sigma_max=smax, sigma_min=smin,
                                s_churn=args.s_churn, s_min=args.s_min, s_max=args.s_max, s_noise=args.s_noise)
    else:
        lat = heun_sample_fn(denoise_fn, args.steps, end - start, args.batch_size, device,
                             generator=gen, sigma_max=smax, sigma_min=smin)

    if getattr(args, "moment_match", False):  # E9
        rm, rs = real_latent_moments(args.cache_path)
        gm = lat.mean(dim=(0, 2, 3)); gs = lat.std(dim=(0, 2, 3))
        lat = apply_moment_match(lat, gm, gs, rm, rs)
        print(f"[moment_match] gen mean/std {gm.tolist()} -> real {rm.tolist()}")

    images = decode_latents(vae, lat, batch_size=16)
    save_images(images, args.output_dir, start_idx=start)
    print(f"Saved {images.shape[0]} images to {args.output_dir} "
          f"({args.sampler} {args.steps} steps, churn={args.s_churn}, w={args.guidance_w}, "
          f"mm={getattr(args,'moment_match',False)}, sigma_data {sigma_data:.3f})")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--run_name", default="p2_edm")
    t.add_argument("--variant", default="base", choices=["base", "large", "tiny"])
    t.add_argument("--max_steps", type=int, default=80000)
    t.add_argument("--batch_size", type=int, default=64)
    t.add_argument("--grad_accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight_decay", type=float, default=1e-2)
    t.add_argument("--warmup_steps", type=int, default=1000)
    t.add_argument("--ema_decay", type=float, default=0.9999)
    t.add_argument("--sigma_data", type=float, default=None, help="default: measured from cache")
    t.add_argument("--mixed_precision", default="bf16" if torch.cuda.is_available() else "no")
    t.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    t.add_argument("--eval_every", type=int, default=2000)
    t.add_argument("--eval_n", type=int, default=2048)
    t.add_argument("--eval_heun_steps", type=int, default=30)
    t.add_argument("--save_every", type=int, default=10000)
    t.add_argument("--save_ema_snapshots", action="store_true",
                   help="save EMA snapshot each save_every (clean D_bad for E8 + E12)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--num_workers", type=int, default=4)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--init_from", default=None,
                   help="warm restart: load UNet weights from this checkpoint dir "
                        "(fresh optimizer + new cosine schedule from --lr)")

    s = sub.add_parser("sanity")
    s.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    s.add_argument("--steps", type=int, default=3000, help="overfit steps (base model)")
    s.add_argument("--lr", type=float, default=1e-4, help="overfit lr (match real training)")
    s.add_argument("--smoke", action="store_true", help="tiny model + fewer steps (local)")

    g = sub.add_parser("sample")
    g.add_argument("--checkpoint_dir", required=True)
    g.add_argument("--output_dir", default="../results")
    g.add_argument("--steps", type=int, default=50)
    g.add_argument("--num_samples", type=int, default=3000)
    g.add_argument("--batch_size", type=int, default=64)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--sigma_data", type=float, default=None)
    g.add_argument("--shard", default=None)
    # sampler (E5/E4)
    g.add_argument("--sampler", default="heun", choices=["heun", "stochastic"])
    g.add_argument("--sigma_min", type=float, default=None)
    g.add_argument("--sigma_max", type=float, default=None)
    g.add_argument("--s_churn", type=float, default=0.0)
    g.add_argument("--s_min", type=float, default=0.0)
    g.add_argument("--s_max", type=float, default=float("inf"))
    g.add_argument("--s_noise", type=float, default=1.0)
    # autoguidance (E8)
    g.add_argument("--d_bad", default=None, help="weaker SAME-model checkpoint for autoguidance")
    g.add_argument("--guidance_w", type=float, default=0.0)
    # moment match (E9)
    g.add_argument("--moment_match", action="store_true")
    g.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))

    args = p.parse_args()
    {"train": train, "sanity": sanity, "sample": sample}[args.cmd](args)


if __name__ == "__main__":
    main()
