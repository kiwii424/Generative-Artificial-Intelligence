#!/usr/bin/env bash
# Full pipeline: sanity check, training, FID-proxy reference, multi-guidance pool, selection.
# Run from this folder. --data_root defaults to the parent folder (override with EDM_DATA_ROOT).
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 0) sampler + preconditioning check (must print SANITY PASSED)
python3 edm.py sanity

# 1) train from scratch
python3 train.py --run_name run1 --variant small --batch_size 128 \
    --precision fp16 --lr 2e-4 --max_steps 120000 --ema_decay 0.9999

# 2) train-distribution FID statistics used by the proxy
python3 make_train_ref.py

# 3) candidate pool: every guidance scale into the same folder
for w in 2 3 4 5 6 8; do
  python3 sample.py --ckpt ../outputs/run1/checkpoints/best_ema.pt \
      --out_dir ../outputs/run1/pool --w "$w" --steps 50 --pool_per_pair 15 \
      --name_prefix "w${w}_" --amp
done

# 4) per-prompt selection under a CLIP-T floor -> final 2,000 images
python3 select.py --pool_dir ../outputs/run1/pool \
    --out_dir ../outputs/run1/generated_images --mode joint \
    --ref_mu ../reference/train_mu.npy --ref_sigma ../reference/train_sigma.npy \
    --clipt_floor 0.28 --report
