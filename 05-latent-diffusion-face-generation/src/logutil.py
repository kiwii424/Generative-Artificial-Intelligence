"""Structured logging for remote training runs.

Everything lands in two artifacts per run:
  outputs/<run>/metrics.jsonl   - one JSON record per line (machine-greppable)
  outputs/<run>/dashboard.png   - single 2x2 status image (loss / FID / bucket loss / lr+grad)

Record types:
  {"type":"train","step":..,"loss":..,"lr":..,"grad_norm":..,"ips":..,"gpu_gb":..,
   "loss_b0".."loss_bK":..}                       # bucket = noise-level bin
  {"type":"eval","step":..,"fid":..,"best_fid":..,"lat_std":..,"lat_mean":..,"eval_s":..}
"""

import json
import time
from pathlib import Path

import torch


class MetricsLogger:
    def __init__(self, out_dir, bucket_labels=None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / "metrics.jsonl"
        self.bucket_labels = bucket_labels or []
        self._t0 = time.time()

    def log(self, rec_type, step, **kv):
        rec = {"type": rec_type, "step": step,
               "wall_s": round(time.time() - self._t0, 1),
               **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in kv.items()}}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def read(self):
        recs = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return recs

    @staticmethod
    def _dedupe(recs):
        """Resume can replay steps - keep the LAST record per (type, step)."""
        d = {}
        for r in recs:
            d[(r["type"], r["step"])] = r
        return sorted(d.values(), key=lambda r: r["step"])

    def dashboard(self, title=""):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        recs = self._dedupe(self.read())
        train = [r for r in recs if r["type"] == "train"]
        evals = [r for r in recs if r["type"] == "eval"]
        if not train and not evals:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(title or self.out_dir.name)

        # (0,0) training loss, log-y
        ax = axes[0][0]
        if train:
            s = [r["step"] for r in train]
            l = [r["loss"] for r in train]
            ax.plot(s, l, alpha=0.3, label="loss")
            if len(l) > 20:  # simple moving average
                k = max(1, len(l) // 50)
                sm = [sum(l[max(0, i - k):i + 1]) / (i + 1 - max(0, i - k)) for i in range(len(l))]
                ax.plot(s, sm, label=f"ma({k})")
            ax.set_yscale("log")
            ax.legend()
        ax.set_title("train loss")
        ax.set_xlabel("step")

        # (0,1) FID with best marker + baselines
        ax = axes[0][1]
        if evals:
            s = [r["step"] for r in evals]
            f = [r["fid"] for r in evals]
            ax.plot(s, f, "o-")
            bi = min(range(len(f)), key=lambda i: f[i])
            ax.annotate(f"best {f[bi]:.1f}@{s[bi]}", (s[bi], f[bi]),
                        textcoords="offset points", xytext=(5, -12), color="red")
            ax.plot(s[bi], f[bi], "r*", markersize=14)
            for y, lbl in [(90, "weak=90"), (50, "strong=50")]:
                if min(f) < y * 2:
                    ax.axhline(y, ls="--", lw=0.8, color="gray")
                    ax.text(s[0], y, lbl, fontsize=8, va="bottom", color="gray")
        ax.set_title("FID (vs public ref)")
        ax.set_xlabel("step")

        # (1,0) per-noise-bucket loss
        ax = axes[1][0]
        if train:
            keys = sorted(k for k in train[-1] if k.startswith("loss_b"))
            for i, k in enumerate(keys):
                pts = [(r["step"], r[k]) for r in train if k in r]
                lbl = self.bucket_labels[i] if i < len(self.bucket_labels) else k
                ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, alpha=0.8)
            ax.set_yscale("log")
            if keys:
                ax.legend(fontsize=8)
        ax.set_title("loss per noise bucket")
        ax.set_xlabel("step")

        # (1,1) lr + grad norm (+ gen latent std from evals)
        ax = axes[1][1]
        if train:
            s = [r["step"] for r in train]
            ax.plot(s, [r.get("grad_norm", float("nan")) for r in train],
                    alpha=0.5, label="grad_norm", color="tab:orange")
            ax.set_ylabel("grad_norm")
            ax2 = ax.twinx()
            ax2.plot(s, [r.get("lr", float("nan")) for r in train], label="lr", color="tab:blue")
            ax2.set_ylabel("lr")
        if evals:
            ax.plot([r["step"] for r in evals], [r.get("lat_std", float("nan")) for r in evals],
                    "g^-", label="gen latent std (~1.0)", alpha=0.7)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title("lr / grad_norm / gen latent std")
        ax.set_xlabel("step")

        fig.tight_layout()
        out = self.out_dir / "dashboard.png"
        fig.savefig(out, dpi=100)
        plt.close(fig)
        return out


class WindowStats:
    """Accumulates loss + per-bucket loss between log points."""

    def __init__(self, n_buckets):
        self.n = n_buckets
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.cnt = 0
        self.bsum = [0.0] * self.n
        self.bcnt = [0] * self.n
        self.t0 = time.time()
        self.steps = 0

    def add(self, per_sample_loss, bucket_idx):
        """per_sample_loss: (B,) tensor; bucket_idx: (B,) long tensor."""
        with torch.no_grad():
            self.sum += per_sample_loss.sum().item()
            self.cnt += per_sample_loss.numel()
            for b in range(self.n):
                m = bucket_idx == b
                k = int(m.sum())
                if k:
                    self.bsum[b] += per_sample_loss[m].sum().item()
                    self.bcnt[b] += k
        self.steps += 1

    def summary(self):
        out = {"loss": self.sum / max(self.cnt, 1),
               "ips": self.steps / max(time.time() - self.t0, 1e-9)}
        for b in range(self.n):
            if self.bcnt[b]:
                out[f"loss_b{b}"] = self.bsum[b] / self.bcnt[b]
        if torch.cuda.is_available():
            out["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return out
