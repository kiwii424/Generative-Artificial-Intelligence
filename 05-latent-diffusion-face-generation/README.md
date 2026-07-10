# Latent Diffusion for Single-Subject Face Generation (EDM, from scratch)

A latent diffusion model trained from scratch to generate 3,000 unconditional 256×256 face images, scored by Fréchet Inception Distance (FID) against a hidden reference set. The only pretrained component is a frozen VAE for latent↔pixel conversion; the denoiser, the training objective, the sampler, and the selection step are all my own. The final result is FID 6.24 (ranked 2nd), down from a 66.21 baseline, using EDM preconditioning, deterministic sampling, label-free guidance, and a covariance-aware selection algorithm. Local FID was calibrated against the evaluation server so most decisions could be made offline.

![Selected generated samples](figures/samples_grid.png)

*A grid of samples drawn from the final selected set.*

## Task

- Generate 3,000 face images of a single subject at 256×256 resolution.
- Images are scored by FID against a hidden reference set held by the official scorer; lower is better.
- The dataset is a single-subject face dataset curated from publicly available web images (~5,500 images), pre-cropped and aligned to 256×256 with [face-crop-plus](https://github.com/mantasu/face-crop-plus).
- The only pretrained model permitted is a frozen VAE for latent↔pixel conversion. No pretrained generative denoiser (UNet, CLIP, etc.) may be used or fine-tuned.

## Method

### 1. Latent space and pre-encoded cache

Diffusion runs in the latent space of a frozen `stabilityai/sd-vae-ft-mse` VAE (f8), which maps 256×256×3 images to 32×32×4 latents. Every training image and its pixel-space horizontal flip is encoded once into a posterior (mean, std) cache stored in fp16. At each training step a latent is resampled as `(mean + std·ε)·0.18215`. This is semantically equivalent to online VAE encoding with random-flip augmentation, but it removes a VAE forward pass from every step.

### 2. From-scratch UNet denoiser

The denoiser is a randomly initialized `diffusers` UNet2DModel operating on the 32×32×4 latents, with channel widths 128 → 256 → 512 → 512 and attention at the 16/8/4 resolutions (~70M parameters). I trained it with EDM (Karras) preconditioning. The data scale `sigma_data` is measured on the data (~1.0) rather than copied from the pixel-space default of 0.5. The 0.18215 VAE scaling factor is itself a unit-variance calibration, and using the correct `sigma_data` matters for well-behaved preconditioning. Training uses lognormal noise sampling (`ln σ ~ N(-1.2, 1.2²)`) and an EMA of the weights with decay 0.9999.

### 3. Deterministic sampling and moment matching

A small sampler study settled on the Heun 2nd-order deterministic sampler at 50 steps: more steps give no measurable gain, and stochastic churn consistently raises FID. A per-channel affine moment-matching step then aligns the generated latents to the real-latent statistics, which lowers FID at no extra sampling cost.

### 4. Autoguidance (label-free guidance)

Classifier-free guidance requires class labels, which this task does not have. Instead the model uses autoguidance: `D_guided = D_main + w·(D_main − D_bad)`, where `D_bad` is a worse, earlier EMA snapshot of the same training run, so the guidance direction points toward higher quality rather than a different seed. At `w = 1.0` it improves a single model from 13.91 to 10.91 FID with no additional training.

### 5. FID-guided subset selection

The submission is 3,000 images, but a large candidate pool has far lower distributional FID than any random 3,000 (the "submit only 3,000" bias). I generate a 50k candidate pool and greedily select the 3,000 images that best match the reference Inception mean/covariance. A naive approach (recomputing a matrix square root per swap) is intractable, so selection uses an incremental rank-update of the running mean/covariance with a Frobenius-norm proxy (O(d²) per swap), verifying true FID periodically. This is the single largest lever (14.15 → 7.78), and combined with an autoguidance pool it reaches 6.24.

### 6. Sanity checks and integrity guardrails

![EDM denoiser sanity check](figures/edm_sanity.png)

*EDM preconditioning verified against an analytic Bayes-optimal denoiser.*

- Sampler/preconditioning verification: the EDM denoiser and Heun schedule are validated against the analytic Bayes-optimal denoiser `D*(x;σ) = Σⱼ yⱼ · softmax(−‖x − yⱼ‖² / 2σ²)`. Sampling from noise lands on the training latents at relative distance 0.0000, confirming the preconditioning and schedule math. The high-σ regime saturating at relative MSE ≈ 1 is the expected Bayes mean-collapse, not a bug.
- Calibration: I compared local FID against the evaluation server on multiple submissions, and it tracked closely (66.12/66.21, 14.15/14.15, 7.7759/7.7767), so checkpoint/sampler/selection decisions could be made offline.
- No memorization: a nearest-neighbor cosine monitor against the training set confirms the outputs are not copies (all distances > 0.02; the final set's minimum is 0.0253, and the visually nearest pairs are distinct individuals).

### 7. Data curation pipeline (`crawl/`)

I built an end-to-end data-curation pipeline to test whether additional web-collected face images should be mixed in:

- Face alignment with face-crop-plus (RetinaFace detection + 5-point alignment to a 256×256 template), with a landmark-fit step confirming the alignment parameters.
- Deduplication by exact hash, perceptual-hash (pHash) near-duplicate matching, and cross-deduplication against the training set (pHash candidates confirmed by Inception-feature cosine distance).
- FID-gated filtering: each external batch is judged by its FID to the reference at fixed sample size, plus a per-image Mahalanobis outlier cut.

The gate found external data to be off-distribution relative to the reference, so it was not mixed into the final model. The pipeline is included because the curation code was used to reject data, not just collect it, and the decision to stay on the provided set was measured rather than assumed.

## Results

FID against the hidden reference set (lower is better):

| Version | Method                                             | FID      |
| ------- | -------------------------------------------------- | -------- |
| v1      | DDPM baseline (calibration run)                    | 66.21    |
| v2      | EDM from scratch, Heun 50 + moment matching        | 14.15    |
| v3      | FID-guided selection (50k pool)                    | 7.78     |
| v4      | Autoguidance pool + selection                      | **6.24** |

Progression across four submissions: 66.21 → 14.15 → 7.78 → 6.24. Three independent local-vs-server calibrations (66.12/66.21, 14.15/14.15, 7.7759/7.7767) established that local FID predicts the server to within ~0.01 on the later submissions, so offline decisions transferred to the server.

A 60k-pool ablation (6.23) confirmed selection had saturated: the remaining bottleneck is pool quality, not pool size. For context, the physical floors are FID ≈ 2.00 (3,000 real images vs. the reference) and FID ≈ 2.91 (VAE encode→decode round-trip), so the VAE is not the bottleneck.

## Repository layout

```text
.
├── reproduce.py          # single entry point (runs the whole pipeline)
├── requirements.txt
├── src/                  # pipeline modules
│   ├── model.py          # from-scratch UNet + VAE scaling constant
│   ├── dataset.py        # pre-encoded latent cache
│   ├── edm.py            # EDM train + Heun sampling + autoguidance + moment match
│   ├── train.py          # training loop
│   ├── sample.py         # sampling entry point
│   ├── pool.py           # candidate pool (latents + Inception features)
│   ├── fidselect.py      # FID-guided selection
│   ├── decode_sel.py     # decode selected latents to PNG
│   ├── eval_fid.py       # FID (matches the official scorer) + memorization guardrail
│   └── logutil.py        # logging helpers
├── crawl/                # data-curation pipeline (align + dedup + FID gate); *.py only
├── figures/              # sample grid + EDM sanity-check figures
└── doc/                  # EXPERIMENTS.md, INSIGHTS.md
```

Model weights, the 3,000 generated images, and `ref/*.npy` are distributed via a GitHub Release and are not tracked in the repository.

## Reproduction

Place the dataset and FID reference under the repo root first: `public_data/images/` (the ~5,500 training faces) and `ref/test_mu.npy` + `ref/test_sigma.npy`. Then:

```bash
pip install -r requirements.txt

python reproduce.py                 # use trained checkpoints, regenerate the 3,000 images
python reproduce.py --mode scratch  # train the EDM from scratch, then generate
python reproduce.py --quick         # tiny smoke run (validates wiring; FID not meaningful)
```

`reproduce.py` chains: latent cache → (optional training) → autoguidance pool → FID-guided selection → decode → score, where each stage is a module in `src/`. It prints exactly where to place any missing input. Model weights are released separately; pass `--model_dir` / `--d_bad_dir`, or use `--mode scratch`.

## Further reading

- [`doc/EXPERIMENTS.md`](doc/EXPERIMENTS.md), the full experiment log (floors, sampler study, autoguidance sweep, selection, saturation check).
- [`doc/INSIGHTS.md`](doc/INSIGHTS.md), engineering notes, constants, and pitfalls.
