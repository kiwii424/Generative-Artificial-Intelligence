"""Bar chart of project 05 FID by submission version.

Values are copied from 05-latent-diffusion-face-generation/doc/EXPERIMENTS.md
(v2 14.15, v3 7.78, v4 6.24, VAE round-trip floor 2.91) and the v1 server score
66.21 from the calibration pairs listed there (66.12 local / 66.21 server).

Run from the repo root:
    python3 05-latent-diffusion-face-generation/figures/make_fid_progression.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SERIES = "#257de0"

rows = [
    ("v1  Phase 1 baseline", 66.21),
    ("v2  EDM, Heun 50 steps", 14.15),
    ("v3  + FID-guided selection (50k pool)", 7.78),
    ("v4  + autoguidance pool", 6.24),
]
VAE_FLOOR = 2.91

labels = [r[0] for r in rows][::-1]
values = [r[1] for r in rows][::-1]

fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

bars = ax.barh(labels, values, height=0.5, color=SERIES, zorder=2)
for b, v in zip(bars, values):
    ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}",
            va="center", ha="left", fontsize=9, color=TEXT)

ax.axvline(VAE_FLOOR, color=TEXT_2, lw=1.2, ls=(0, (6, 4)), zorder=3)
ax.text(VAE_FLOOR + 0.6, 3.45, f"VAE round-trip floor {VAE_FLOOR:.2f}",
        fontsize=8, color=TEXT_2, va="bottom")

ax.set_xlim(0, 75)
ax.set_ylim(-0.5, 3.9)
ax.set_xlabel("FID vs. hidden reference set, 3,000 images (lower is better)",
              fontsize=9, color=TEXT_2)
ax.tick_params(axis="x", colors=TEXT_2, labelsize=8, length=0)
ax.tick_params(axis="y", colors=TEXT, labelsize=9, length=0)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

fig.tight_layout()
out = Path(__file__).resolve().parent / "fid_progression.png"
fig.savefig(out, facecolor=SURFACE)
print(out)
