# Conditional EDM diffusion from scratch (64×64, CLIP-conditioned)

A conditional pixel-space diffusion model trained from scratch: given an `(animal, object)` prompt, it draws both subjects in one 64×64 image. The final 2,000-image submission scored **FID 27.88** and **CLIP-T 0.2800** on the evaluation server, which ranked 1st on FID (not on the combined score, which weights FID and CLIP-T 50/50).

![One sample per condition pair, 10×10.](figures/samples_grid.png)

*One sample per condition pair (10 animals × 10 objects).*

## Problem

- 100 prompts (10 animals × 10 objects, for example `shark + sneaker`), 20 images each: 2,000 images at 64×64.
- Scored 50/50 on FID and CLIP-T against a hidden test set.
- The diffusion network must be trained from scratch: no pretrained UNet, Transformer or diffusion pipeline. A frozen CLIP `ViT-B/32` is allowed for conditioning and evaluation only.

## Approach

![Model and selection pipeline](figures/pipeline.svg)

All code is in [`scripts/`](scripts); the UNet, EDM preconditioning and loss, Heun sampler, training loop and EMA are written by hand without a diffusion library. Notes the diagram does not show:

- [`model.py`](scripts/model.py): channels `128 → 256 → 384 → 512` at `64/32/16/8`, 2 residual blocks per stage; noise level embedded as `0.25·ln σ` → Fourier features → MLP.
- [`edm.py`](scripts/edm.py): Karras preconditioning with `sigma_data` measured on the training set in [-1, 1] (0.6311) instead of assumed; Karras σ schedule with ρ = 7, σ ∈ [0.002, 80]. `python edm.py sanity` runs an analytic Bayes-optimal denoiser and a one-batch overfit through the same sampler before any long training.
- [`train.py`](scripts/train.py): AdamW, warmup then cosine decay, batch 128, fp16 with a GradScaler (the training GPU has no bf16 tensor cores), EMA 0.9999, horizontal flips, inline FID and CLIP-T with early stopping.
- FID proxy: the bundled offline FID reference is not the one the server uses. Scoring against the training-set statistics predicts the server instead (`server ≈ 0.93·proxy + 8.6` across runs), so [`select.py`](scripts/select.py) optimizes against that proxy. Offline CLIP-T matches the official scorer exactly.
- Selection: high guidance favours CLIP-T and low guidance favours diversity, so each prompt is oversampled at all six scales. Within each prompt, swaps minimize `‖μ − μ_ref‖² + ‖diag Σ − diag Σ_ref‖²`, keeping the set with the lowest true FID whose mean CLIP-T stays above the floor.

## Results

| Metric | Score | Strongest reference baseline |
| ------ | ----- | ---------------------------- |
| FID (↓) | **27.88** | ≤ 49.25 |
| CLIP-T (↑) | **0.2800** | ≥ 0.2703 |
| Min. generated→train cosine distance (Inception) | 0.051; 0 of 2,000 below 0.02 | not scored |

The offline proxy (20.78) predicted the server FID within calibration error (`0.93·20.78 + 8.6 ≈ 27.9`).

## How to run

`bash scripts/run.sh` runs the whole pipeline: sanity check, training, proxy reference, six-scale pool, selection. The dataset, reference statistics and trained weights (`model.pth`, ~216 MB) are not in git.

## What I wrote vs what was provided

| Provided with the task | Written by me (`scripts/`) |
| ---------------------- | -------------------------- |
| Task definition, training images, 100 prompts, hidden test set and evaluation server | UNet, EDM preconditioning and loss, Heun + CFG sampler, EMA, training loop |
| Baseline thresholds (`BASELINE_FID = 49.2545`, `BASELINE_CLIPT = 0.2703` in `config.py`) | FID proxy calibration, multi-guidance oversampling, CLIP-T-floored selection |
| Frozen CLIP `ViT-B/32` and Inception weights (third-party) | Sanity gate, memorization audit, diagnostics |
