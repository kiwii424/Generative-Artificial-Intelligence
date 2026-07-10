"""EDM preconditioning, loss, and Karras-Heun sampler with CFG (from scratch, no diffusers).

train and sample share one preconditioning code path.
CLI:  python edm.py sanity [--smoke]   # analytic sampler check + tiny overfit
"""
import argparse
import math

import torch
import torch.nn.functional as F

import config as C

SIGMA_MIN, SIGMA_MAX, RHO = C.SIGMA_MIN, C.SIGMA_MAX, C.RHO
P_MEAN, P_STD = C.P_MEAN, C.P_STD


# Preconditioning (the one shared path)

def edm_precond(model, x, sigma, sigma_data, clip, a_idx, o_idx, drop):
    """D(x; sigma) = c_skip*x + c_out * F_theta(c_in*x, c_noise, cond)."""
    s = sigma.view(-1, 1, 1, 1)
    sd = sigma_data
    c_skip = sd ** 2 / (s ** 2 + sd ** 2)
    c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
    c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
    c_noise = 0.25 * torch.log(sigma)
    F_x = model(c_in * x, c_noise, clip, a_idx, o_idx, drop)
    return c_skip * x + c_out * F_x


def edm_loss(model, x, sigma_data, clip, a_idx, o_idx, p_drop=0.15,
             generator=None, log_uniform_sigma=False):
    """Weighted EDM denoising loss; CFG dropout applied per-sample with prob p_drop."""
    b = x.shape[0]
    if log_uniform_sigma:
        u = torch.rand(b, device=x.device, generator=generator)
        ln_sigma = math.log(SIGMA_MIN) + u * (math.log(SIGMA_MAX) - math.log(SIGMA_MIN))
    else:
        ln_sigma = P_MEAN + P_STD * torch.randn(b, device=x.device, generator=generator)
    sigma = ln_sigma.exp().clamp(SIGMA_MIN, SIGMA_MAX)
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    noisy = x + sigma.view(-1, 1, 1, 1) * noise
    drop = torch.rand(b, device=x.device, generator=generator) < p_drop
    denoised = edm_precond(model, noisy, sigma, sigma_data, clip, a_idx, o_idx, drop)
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    per_sample = F.mse_loss(denoised.float(), x.float(), reduction="none").mean(dim=(1, 2, 3))
    weighted = weight * per_sample
    return weighted.mean(), sigma.detach(), weighted.detach()


# Sampling

def karras_sigmas(n, device, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN):
    i = torch.arange(n, dtype=torch.float64)
    sig = (sigma_max ** (1 / RHO) + i / (n - 1) *
           (sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    return torch.cat([sig, torch.zeros(1)]).float().to(device)  # append sigma_N = 0


def make_cfg_denoiser(model, sigma_data, clip, a_idx, o_idx, w=1.0, interval=None):
    """denoise_fn(x, sigma) with classifier-free guidance D = D(0) + w*(D(c)-D(0)).
    interval=(lo,hi): apply w only when sigma in [lo,hi]; else plain conditional (w=1)."""
    B = a_idx.shape[0]
    false_drop = torch.zeros(B, dtype=torch.bool, device=a_idx.device)
    true_drop = torch.ones(B, dtype=torch.bool, device=a_idx.device)

    def denoise(x, sigma):
        d_cond = edm_precond(model, x, sigma, sigma_data, clip, a_idx, o_idx, false_drop)
        s = float(sigma.reshape(-1)[0])
        w_eff = w if (interval is None or interval[0] <= s <= interval[1]) else 1.0
        if w_eff == 1.0:
            return d_cond
        d_uncond = edm_precond(model, x, sigma, sigma_data, clip, a_idx, o_idx, true_drop)
        return d_uncond + w_eff * (d_cond - d_uncond)

    return denoise


@torch.no_grad()
def heun_sample(denoise_fn, n_steps, shape, n_samples, batch_size, device,
                generator=None, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN,
                x_init=None, progress=False):
    """Heun 2nd-order deterministic sampler. Noise drawn on CPU (seed = device-independent)."""
    sigmas = karras_sigmas(n_steps, device, sigma_max, sigma_min)
    out, done = [], 0
    pbar = None
    if progress:
        from tqdm import tqdm
        pbar = tqdm(total=n_samples, desc="Heun", ncols=0)
    while done < n_samples:
        bs = min(batch_size, n_samples - done)
        if x_init is not None:
            x = x_init[done:done + bs].to(device)
        else:
            x = torch.randn((bs, *shape), generator=generator).to(device) * sigmas[0]
        for i in range(n_steps):
            s_i, s_n = sigmas[i], sigmas[i + 1]
            d = (x - denoise_fn(x, s_i.expand(bs))) / s_i
            x_next = x + (s_n - s_i) * d
            if s_n > 0:
                d2 = (x_next - denoise_fn(x_next, s_n.expand(bs))) / s_n
                x_next = x + (s_n - s_i) * (d + d2) / 2
            x = x_next
        out.append(x.cpu())
        done += bs
        if pbar:
            pbar.update(bs)
    if pbar:
        pbar.close()
    return torch.cat(out)


@torch.no_grad()
def generate(model, sigma_data, a_idx, o_idx, clip, w=1.0, interval=None,
             n_steps=32, batch_size=128, device=None, seed=0,
             sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, progress=False):
    """One image per conditioning row (output aligned to inputs). Returns (N,3,64,64)
    in data space [-1,1] on CPU. Loops conditioning in chunks; CFG denoiser per chunk."""
    device = device or next(model.parameters()).device
    model.eval()
    N = a_idx.shape[0]
    outs = []
    rng = range(0, N, batch_size)
    if progress:
        from tqdm import tqdm
        rng = tqdm(rng, desc=f"gen w={w}", ncols=0)
    for i in rng:
        a = a_idx[i:i + batch_size].to(device)
        o = o_idx[i:i + batch_size].to(device)
        c = clip[i:i + batch_size].to(device)
        bs = a.shape[0]
        denoise = make_cfg_denoiser(model, sigma_data, c, a, o, w, interval)
        gen = torch.Generator().manual_seed(seed + i)
        x = heun_sample(denoise, n_steps, (3, 64, 64), bs, bs, device,
                        generator=gen, sigma_max=sigma_max, sigma_min=sigma_min)
        outs.append(x)
    return torch.cat(outs)


def measure_sigma_data(images):
    """std of pixel values in [-1,1]. images: (N,3,H,W) tensor."""
    return float(images.std().item())


# Sanity gate

def sanity(device, smoke=True):
    """Analytic-denoiser sampler check (no model, gated) plus a tiny overfit.
    Uses random [-1,1] points: the Heun ODE with the Bayes-optimal denoiser for a
    delta-mixture must land on a data point -> isolates sampler/schedule correctness.
    The overfit then checks precond + conditioning plumbing across sigmas.
    """
    torch.manual_seed(0)
    n = 8
    batch = torch.rand(n, 3, 64, 64, device=device) * 2 - 1
    sd = measure_sigma_data(batch)
    print(f"sigma_data(batch) = {sd:.4f}")

    # 0) analytic sampler check (gated)
    def analytic(x, sigma):
        d2 = ((x.unsqueeze(1) - batch.unsqueeze(0)) ** 2).sum(dim=(2, 3, 4))  # (B,n)
        wgt = torch.softmax(-d2 / (2 * sigma.view(-1, 1) ** 2), dim=1)
        return torch.einsum("bn,nchw->bchw", wgt, batch)

    gen = torch.Generator().manual_seed(0)
    lat = heun_sample(analytic, 40, (3, 64, 64), n, n, device, generator=gen)
    d = ((lat.to(device).unsqueeze(1) - batch.unsqueeze(0)) ** 2).mean(dim=(2, 3, 4))
    rel = (d.min(dim=1).values / batch.var()).cpu()
    analytic_ok = bool((rel < 0.02).all())
    print("[0] analytic NN rel dist:", [f"{v:.4f}" for v in rel.tolist()],
          "OK" if analytic_ok else "BAD (Heun sampler/schedule wrong)")

    # 1) tiny/small overfit -> precond + plumbing
    from model import build_unet
    net = build_unet(10, 10, "tiny" if smoke else "small").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    clip = torch.zeros(n, C.CLIP_DIM, device=device)
    a = torch.zeros(n, dtype=torch.long, device=device)
    o = torch.zeros(n, dtype=torch.long, device=device)
    steps = 300 if smoke else 1500
    last = None
    for st in range(steps):
        loss, _, _ = edm_loss(net, batch, sd, clip, a, o, p_drop=0.0, log_uniform_sigma=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        last = loss.item()
    print(f"overfit final loss = {last:.4f} ({steps} steps)")

    net.eval()
    drop0 = torch.zeros(n, dtype=torch.bool, device=device)
    ok = analytic_ok
    with torch.no_grad():
        for s in [0.05, 0.2, 1.0, 5.0, 20.0, 80.0]:
            sig = torch.full((n,), s, device=device)
            noisy = batch + sig.view(-1, 1, 1, 1) * torch.randn_like(batch)
            rec = edm_precond(net, noisy, sig, sd, clip, a, o, drop0)
            rel_mse = (F.mse_loss(rec, batch) / batch.var()).item()
            bound = 0.6 if s <= 1.0 else 1.6
            good = rel_mse < bound
            gate = (not smoke)  # tiny model is report-only
            if gate:
                ok &= good
            print(f"  sigma={s:6.2f}  rel_mse={rel_mse:.4f}  [{'OK' if good else 'BAD'}]"
                  + ("" if gate else " (report-only)"))

    print("SANITY", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sanity")
    s.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.cmd == "sanity":
        sanity(C.get_device(), smoke=args.smoke)
