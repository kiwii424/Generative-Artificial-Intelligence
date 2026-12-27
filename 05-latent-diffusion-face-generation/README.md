# Latent diffusion for single-subject face generation (EDM, from scratch)

A latent diffusion model trained from scratch to generate 3,000 unconditional 256×256 face images, scored only by FID against a hidden reference set. The final submission scored **FID 6.24**, down from 66.21 for the first baseline, and ranked 2nd (FID is the task's only metric).

![Selected generated samples](figures/samples_grid.png)

*Samples from the final selected set.*

## Problem

- Training data: ~5,500 aligned 256×256 images of one subject, curated from public web images and cropped with [face-crop-plus](https://github.com/mantasu/face-crop-plus).
- The only pretrained model allowed is a frozen VAE for latent↔pixel conversion. The denoiser must be trained from scratch.
- The score is FID of exactly 3,000 images against the hidden reference statistics; lower is better.

## Approach

![Pipeline from reproduce.py](figures/pipeline.svg)

Each box is a step of [`reproduce.py`](reproduce.py), backed by a module in [`src/`](src). Notes the diagram does not show:

- Latent cache: each image and its horizontal flip are encoded once; each training step draws `(mean + std·ε)·0.18215`, which equals online encoding with flip augmentation without a VAE pass per step.
- EDM: `sigma_data` is measured on the scaled latents (~1.0) instead of copying the pixel-space 0.5; noise levels follow `ln σ ~ N(-1.2, 1.2²)`.
- Sampler: Heun at 50 steps matched 100 steps (14.15 vs 14.14), and stochastic churn raised FID (14.86 at churn 10, 15.64 at 40). Moment matching aligns each latent channel's mean and std to the real latents (14.15 → 13.91).
- Autoguidance: `D = D_main + w·(D_main - D_bad)`, with `D_bad` an earlier EMA snapshot of the same run. The task has no labels, so classifier-free guidance is not available. At `w = 1.0` one model goes from 13.91 to 10.91 with no extra training.
- Selection: picking 3,000 of a 50,000-image pool to match the reference Inception mean and covariance. Recomputing a matrix square root per swap is intractable, so the swaps use incremental rank updates of the running mean and covariance with a Frobenius-norm proxy (O(d²) per swap) and check the true FID periodically.

### Checks

![EDM denoiser sanity check](figures/edm_sanity.png)

*Sampling with the analytic Bayes-optimal denoiser `D*(x;σ) = Σⱼ yⱼ · softmax(−‖x − yⱼ‖² / 2σ²)` lands on the training latents (relative distance 0.0000). The relative MSE near 1 at high σ is the expected collapse to the data mean.*

- Local FID matched the evaluation server on three submissions (66.12 vs 66.21, 14.15 vs 14.15, 7.7759 vs 7.7767), so later decisions were made offline.
- Memorization: the minimum nearest-neighbor cosine distance from the final set to the training set is 0.0253 (threshold 0.02), and the visually nearest pairs are different people.

### Extra web data (`crawl/`)

A curation pipeline tested whether extra web-collected faces should be mixed in: face-crop-plus alignment, exact-hash and pHash deduplication (also against the training set), a Mahalanobis outlier cut, and an FID gate. The external set moved FID away from the reference (5.74 for training + external vs 0.149 for the training set alone), so the final model uses only the provided data.

## Results

![FID by submission version](figures/fid_progression.png)

A 60,000-image pool gave 6.23 against 6.24 from 50,000, so selection had saturated and pool quality is the limit. Floors for 3,000 images: 2.00 for real images and 2.91 for a VAE encode→decode round trip. Every run is in [`doc/EXPERIMENTS.md`](doc/EXPERIMENTS.md); constants and pitfalls are in [`doc/INSIGHTS.md`](doc/INSIGHTS.md).

## How to run

`pip install -r requirements.txt && python reproduce.py` regenerates the 3,000 images from the trained checkpoints (`--mode scratch` trains first, `--quick` is a smoke test). It stops and prints where to put any missing input: `public_data/images/`, `ref/test_mu.npy`, `ref/test_sigma.npy`, and the two EMA checkpoints (`--model_dir`, `--d_bad_dir`), which are not in git.

## What I wrote vs what was provided

| Provided with the task | Written by me |
| ---------------------- | ------------- |
| Task rules, ~5,500 aligned training faces, reference statistics `ref/test_mu.npy`, `ref/test_sigma.npy`, evaluation server | `src/` (EDM training, Heun sampler, autoguidance, moment matching, FID-guided selection, FID evaluation), `reproduce.py`, `crawl/` |
| Frozen `stabilityai/sd-vae-ft-mse` VAE, `diffusers` UNet2DModel class, Inception weights (third-party) | Experiment log and calibration in `doc/` |
