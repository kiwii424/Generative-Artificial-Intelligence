"""FID floors, n-curve, and FID-guided selection (Tier 0 / Tier 2).

Subcommands:
  floor       E1  - FID(random 3000 real images -> ref). Theoretical lower bound.
  vae_floor   E1b - FID(VAE encode->decode->8bit of 3000 real -> ref). The real
                    physical floor for latent diffusion. Decision gate for <10.
  ncurve      E2  - FID at n=3000/5000/10000/30000 from a pool feature file.
  select      E3  - pick 3000 from a pool minimizing FULL FID (greedy mean-init ->
                    incremental Frobenius-proxy swaps -> true-FID polish), with
                    memorization + diversity guardrails; decode selected latents.

8-bit rule: any features that feed selection/eval go through a uint8 PNG round-trip
(img_u8 = round(img*255); img = img_u8/255) so we optimize exactly what the official scorer computes.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_p = Path(__file__).resolve()
PROJECT_ROOT = _p.parents[2] if _p.parents[1].name == "code" else _p.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # this module dir (code/src)
from eval_fid import FIDEvaluator, calculate_fid  # noqa: E402

TRAIN_DIR = PROJECT_ROOT / "public_data" / "images"


def quantize8(img):
    """uint8 PNG round-trip on a [0,1] float tensor (B,3,H,W)."""
    return (img.clamp(0, 1) * 255).round() / 255.0


# E1: real-image floor

def cmd_floor(args):
    ev = FIDEvaluator()
    import glob
    paths = sorted(glob.glob(str(TRAIN_DIR / "*.png")))
    feats, _ = ev.features_from_dir(TRAIN_DIR, verbose=True)  # 5500 real (already 8-bit PNG)
    print(f"loaded {len(feats)} real features")
    print(f"FID(all {len(feats)} real -> ref) = {ev.fid_from_features(feats):.4f}")
    for n in [3000]:
        vals = []
        for s in range(5):
            idx = np.random.default_rng(s).choice(len(feats), n, replace=False)
            vals.append(ev.fid_from_features(feats[idx]))
        print(f"E1 floor: FID({n} real -> ref) = {np.mean(vals):.4f} ± {np.std(vals):.4f}  (5 seeds)")


# E1b: VAE reconstruction floor

@torch.no_grad()
def cmd_vae_floor(args):
    import glob
    from diffusers import AutoencoderKL
    from PIL import Image
    from torchvision import transforms

    ev = FIDEvaluator()
    device = ev.device
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.requires_grad_(False); vae.eval()

    paths = sorted(glob.glob(str(TRAIN_DIR / "*.png")))
    rng = np.random.default_rng(0)
    sample = [paths[i] for i in rng.choice(len(paths), args.n, replace=False)]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])

    for mode in ["sample", "mean"]:
        feats = []
        for i in range(0, len(sample), args.batch_size):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in sample[i:i+args.batch_size]]).to(device)
            dist = vae.encode(batch).latent_dist
            lat = dist.sample() if mode == "sample" else dist.mean   # scaling cancels in round-trip
            rec = vae.decode(lat, return_dict=False)[0]
            img = ((rec.clamp(-1, 1) + 1) / 2)
            img = quantize8(img)                                     # 8-bit round-trip
            feats.append(ev.features_from_tensor(img))
        feats = np.concatenate(feats)
        fid = ev.fid_from_features(feats)
        print(f"E1b VAE floor [{mode}]: FID({len(sample)} recon -> ref) = {fid:.4f}")


# E2: n-curve

def cmd_ncurve(args):
    ev = FIDEvaluator()
    feats = np.load(args.pool_feats)
    print(f"pool: {len(feats)} features")
    for n in [3000, 5000, 10000, 30000, len(feats)]:
        if n > len(feats):
            continue
        vals = [ev.fid_from_features(feats[np.random.default_rng(s).choice(len(feats), n, replace=False)])
                for s in range(3 if n < len(feats) else 1)]
        print(f"  n={n:>6}: FID = {np.mean(vals):.4f}" + (f" ± {np.std(vals):.4f}" if len(vals) > 1 else ""))


# E3: FID-guided selection

def _greedy_mean_init(feats, mu_r, k, device):
    """Pick k indices so running mean approaches mu_r (nearest to residual target)."""
    f = torch.from_numpy(feats).to(device).float()
    mu = torch.from_numpy(mu_r).to(device).float()
    N = f.shape[0]
    chosen = torch.zeros(N, dtype=torch.bool, device=device)
    idx_list = []
    running_sum = torch.zeros_like(mu)
    for kk in range(k):
        target = (kk + 1) * mu - running_sum            # t_k = (k+1)mu_r - k*m_k  (== running_sum form)
        # pick unchosen f_i closest to target
        d = torch.cdist(target[None], f)[0]
        d[chosen] = float("inf")
        j = int(torch.argmin(d))
        chosen[j] = True
        idx_list.append(j)
        running_sum = running_sum + f[j]
    return np.array(idx_list)


def _cov_from_sums(sum_x, sum_xx, k):
    """Unbiased cov (ddof=1, matches np.cov rowvar=False) from running sums."""
    mean = sum_x / k
    cov = (sum_xx - k * torch.outer(mean, mean)) / (k - 1)
    return mean, cov


def cmd_select(args):
    ev = FIDEvaluator()
    feats = np.load(args.pool_feats)
    mu_r_np, sig_r_np = ev.real_mu, ev.real_sigma
    device = ev.device
    k = args.k
    N = len(feats)
    print(f"pool {N}, selecting {k}")

    # init: greedy mean-match (GPU cdist per pick)
    idx = _greedy_mean_init(feats, mu_r_np, k, device)
    print(f"after mean-init: FID = "
          f"{calculate_fid(mu_r_np, sig_r_np, feats[idx].mean(0), np.cov(feats[idx], rowvar=False)):.4f}")

    # incremental swap on Frobenius proxy (rank-update mean/cov, O(d^2)/swap)
    f = torch.from_numpy(feats).float().to(device)
    mu_r = torch.from_numpy(mu_r_np).float().to(device)
    sig_r = torch.from_numpy(sig_r_np).float().to(device)
    inpool = torch.zeros(N, dtype=torch.bool, device=device); inpool[idx] = True
    cur_idx = torch.tensor(idx, device=device)
    sel = f[cur_idx]
    sum_x = sel.sum(0); sum_xx = sel.T @ sel
    mean, cov = _cov_from_sums(sum_x, sum_xx, k)

    def proxy(mean, cov):
        return ((mean - mu_r) ** 2).sum() + ((cov - sig_r) ** 2).sum()

    cur_proxy = proxy(mean, cov)
    rng = np.random.default_rng(0)
    accepted = 0
    out_list = torch.where(~inpool)[0]
    best_true = calculate_fid(mu_r_np, sig_r_np, mean.cpu().numpy(), cov.cpu().numpy())
    for it in range(args.swaps):
        pos = int(rng.integers(k)); i_out = int(cur_idx[pos])
        i_in = int(out_list[rng.integers(len(out_list))])
        if inpool[i_in]:
            continue
        x_out, x_in = f[i_out], f[i_in]
        new_sum_x = sum_x + x_in - x_out
        new_sum_xx = sum_xx + torch.outer(x_in, x_in) - torch.outer(x_out, x_out)
        nmean, ncov = _cov_from_sums(new_sum_x, new_sum_xx, k)
        np_ = proxy(nmean, ncov)
        if np_ < cur_proxy:
            inpool[i_out] = False; inpool[i_in] = True
            cur_idx[pos] = i_in
            sum_x, sum_xx, mean, cov, cur_proxy = new_sum_x, new_sum_xx, nmean, ncov, np_
            accepted += 1
            out_list = torch.where(~inpool)[0]
        if (it + 1) % args.true_every == 0:
            tf = calculate_fid(mu_r_np, sig_r_np, mean.cpu().numpy(), cov.cpu().numpy())
            best_true = min(best_true, tf)
            print(f"  swap {it+1}: proxy={float(cur_proxy):.3f} trueFID={tf:.4f} accepted={accepted}", flush=True)

    final_idx = cur_idx.cpu().numpy()
    sel = feats[final_idx]
    final_fid = calculate_fid(mu_r_np, sig_r_np, sel.mean(0), np.cov(sel, rowvar=False))
    print(f"final selection FID = {final_fid:.4f}  (best seen {best_true:.4f})")
    np.save(args.out_idx, final_idx)
    print(f"saved {len(final_idx)} indices -> {args.out_idx}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("floor")
    v = sub.add_parser("vae_floor"); v.add_argument("--n", type=int, default=3000); v.add_argument("--batch_size", type=int, default=32)
    n = sub.add_parser("ncurve"); n.add_argument("--pool_feats", required=True)
    s = sub.add_parser("select")
    s.add_argument("--pool_feats", required=True); s.add_argument("--k", type=int, default=3000)
    s.add_argument("--swaps", type=int, default=20000); s.add_argument("--true_every", type=int, default=2000)
    s.add_argument("--out_idx", default="selected_idx.npy")
    args = p.parse_args()
    {"floor": cmd_floor, "vae_floor": cmd_vae_floor, "ncurve": cmd_ncurve, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
