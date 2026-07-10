"""Step 0 (template) + Step 2 (align) of the data-expansion pipeline.

template: detect 5-pt landmarks on a sample of the provided 5500 images,
  compare their mean positions against face-crop-plus's theoretical template
  positions for a grid of face_factor values -> confirms the reference parameters.

align: QC-filter raw crawled images and crop/align them with face-crop-plus
  using the confirmed parameters, outputting 256x256 RGB PNGs + a report.

Usage:
  python process.py template
  python process.py align --raw_dir raw/batch1 --out_dir processed/batch1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "face-crop-plus" / "src"))

from face_crop_plus.models import RetinaFace  # noqa: E402
from face_crop_plus.utils import STANDARD_LANDMARKS_5  # noqa: E402

TRAIN_DIR = PROJECT_ROOT / "public_data" / "images"
TEMPLATE_PATH = Path(__file__).parent / "template_stats.json"


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def template_positions(face_factor, output_size=256):
    """Theoretical landmark positions face-crop-plus produces for a face_factor."""
    pts = STANDARD_LANDMARKS_5.copy()
    pts *= output_size * face_factor
    pts += (1 - face_factor) * output_size / 2
    return pts  # (5,2)


@torch.no_grad()
def detect_landmarks(image_paths, device, batch_size=32, strategy="largest",
                     det_threshold=0.6, size=None):
    """Run RetinaFace on equal-sized images; returns (landmarks (N,5,2), kept_indices).
    Images must all share the same size (true for the 5500 set at 256)."""
    model = RetinaFace(strategy=strategy, vis=det_threshold)
    model.load(device=device)
    all_lms, all_idx = [], []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        imgs = []
        for p in batch_paths:
            im = Image.open(p).convert("RGB")
            if size is not None:
                im = im.resize((size, size))
            imgs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).float())
        x = torch.stack(imgs).to(device)
        lms, idx = model.predict(x)  # lms: (n_faces,5,2), idx maps to batch positions
        for j, lm in zip(idx, lms):
            all_idx.append(i + j)
            all_lms.append(lm)
    return np.array(all_lms), all_idx


def cmd_template(args):
    device = get_device()
    paths = sorted(TRAIN_DIR.glob("*.png"))
    rng = np.random.default_rng(0)
    sample = [paths[i] for i in rng.choice(len(paths), size=args.n, replace=False)]
    print(f"Detecting landmarks on {len(sample)} of {len(paths)} training images ({device})...")
    lms, idx = detect_landmarks(sample, device, strategy="largest")
    print(f"Detected a face in {len(idx)}/{len(sample)} images")

    mean = lms.mean(axis=0)            # (5,2)
    std = lms.std(axis=0)
    eye_dist = np.linalg.norm(lms[:, 1] - lms[:, 0], axis=1)

    print("\nMeasured mean landmarks (px @256):")
    names = ["eye_L", "eye_R", "nose", "mouth_L", "mouth_R"]
    for n, m, s in zip(names, mean, std):
        print(f"  {n:8s} ({m[0]:6.1f}, {m[1]:6.1f})  ±({s[0]:.1f},{s[1]:.1f})")
    print(f"  eye_dist {eye_dist.mean():.1f} ± {eye_dist.std():.1f}")

    print("\nface_factor fit (mean |err| px over 5 points):")
    best = None
    for ff in [0.55, 0.60, 0.65, 0.70, 0.75]:
        tgt = template_positions(ff)
        err = np.abs(tgt - mean).mean()
        flag = ""
        if best is None or err < best[1]:
            best = (ff, err)
            flag = " <-"
        print(f"  face_factor={ff:.2f}  err={err:5.2f}px{flag}")
    ff, err = best
    print(f"\nBest: face_factor={ff} (err {err:.2f}px) "
          f"{'== matches reference defaults' if abs(ff - 0.65) < 1e-9 and err < 3 else ''}")

    TEMPLATE_PATH.write_text(json.dumps({
        "face_factor": ff, "fit_err_px": round(float(err), 3),
        "mean_landmarks": mean.tolist(), "std_landmarks": std.tolist(),
        "eye_dist_mean": float(eye_dist.mean()), "eye_dist_std": float(eye_dist.std()),
        "n_detected": len(idx), "n_sampled": len(sample),
    }, indent=2))
    print(f"Saved {TEMPLATE_PATH}")


def cmd_align(args):
    """Step 2: QC + align. Two passes:
    1. Our RetinaFace pass on ORIGINAL images: face count, confidence, source
       face size (eye-dist based), yaw/profile heuristic, grayscale check.
    2. face-crop-plus Cropper with confirmed face_factor for the actual crop.
    """
    from face_crop_plus import Cropper

    tpl = json.loads(TEMPLATE_PATH.read_text())
    face_factor = tpl["face_factor"]
    device = get_device()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"total": 0, "no_face": 0, "multi_face": 0, "small_face": 0,
              "profile": 0, "grayscale": 0, "decode_error": 0, "kept": 0}

    # pass 1: QC on originals, BATCHED (letterbox to a square so a batch shares
    # H,W; RetinaFace runs ~16x faster than per-image on MPS)
    from tqdm import tqdm
    DET = 640  # letterbox detection canvas
    model = RetinaFace(strategy="all", vis=0.6)
    model.load(device=device)
    ok_paths = []
    paths = [p for p in sorted(raw_dir.rglob("*")) if p.suffix.lower() in
             {".jpg", ".jpeg", ".png", ".webp", ".bmp"} and "_dupes" not in p.parts
             and "_outliers" not in p.parts]
    report["total"] = len(paths)

    def letterbox(im):
        """Return (canvas array uint8 HxWx3, scale) preserving aspect on DETxDET."""
        s = DET / max(im.size)
        nw, nh = max(1, int(im.width * s)), max(1, int(im.height * s))
        canvas = np.full((DET, DET, 3), 114, np.uint8)
        canvas[:nh, :nw] = np.array(im.resize((nw, nh)))
        return canvas, s

    bs = args.det_batch
    for i in tqdm(range(0, len(paths), bs), desc="QC", ncols=0):
        chunk = paths[i:i + bs]
        tensors, metas = [], []
        for p in chunk:
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                report["decode_error"] += 1
                continue
            arr = np.array(im)
            if (np.abs(arr[..., 0].astype(int) - arr[..., 1]).mean() < 1.0 and
                    np.abs(arr[..., 1].astype(int) - arr[..., 2]).mean() < 1.0):
                report["grayscale"] += 1
                continue
            canvas, s = letterbox(im)
            tensors.append(torch.from_numpy(canvas).permute(2, 0, 1).float())
            metas.append((p, s))
        if not tensors:
            continue
        x = torch.stack(tensors).to(device)
        try:
            with torch.no_grad():
                lms, idx = model.predict(x)   # lms (F,5,2), idx maps face->batch row
        except RuntimeError:
            report["decode_error"] += len(metas)
            continue
        # group landmark rows by image
        per_img = {}
        for row, b in enumerate(idx):
            per_img.setdefault(b, []).append(lms[row])
        for b, (p, s) in enumerate(metas):
            faces = per_img.get(b, [])
            if len(faces) == 0:
                report["no_face"] += 1
                continue
            if len(faces) > 1:
                report["multi_face"] += 1
                continue
            lm = faces[0]
            eye_dist = np.linalg.norm(lm[1] - lm[0]) / s   # back to original px
            est_face_px = eye_dist / max(tpl["eye_dist_mean"], 1e-6) * 256
            if est_face_px < args.min_face_px:
                report["small_face"] += 1
                continue
            nose_ratio = (lm[2][0] - lm[0][0]) / max(lm[1][0] - lm[0][0], 1e-6)
            if not (0.25 < nose_ratio < 0.75):
                report["profile"] += 1
                continue
            ok_paths.append(p)

    print(f"QC pass: {len(ok_paths)}/{len(paths)} passed  {report}")

    # pass 2: crop with face-crop-plus (link passed files into a temp dir)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for p in ok_paths:
            # unique flat name keyed by relative path
            flat = str(p.relative_to(raw_dir)).replace("/", "__")
            (tmp / flat).symlink_to(p.resolve())
        cropper = Cropper(output_size=256, face_factor=face_factor,
                          strategy="largest", det_threshold=0.6,
                          output_format="png", device=device,
                          num_processes=1)
        cropper.process_dir(input_dir=str(tmp), output_dir=str(out_dir))

    produced = list(out_dir.glob("*.png"))
    report["kept"] = len(produced)
    (out_dir / "_align_report.json").write_text(json.dumps(report, indent=2))
    print(f"Aligned {len(produced)} images -> {out_dir}")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--n", type=int, default=500)
    a = sub.add_parser("align")
    a.add_argument("--raw_dir", required=True)
    a.add_argument("--out_dir", required=True)
    a.add_argument("--min_face_px", type=int, default=200)
    a.add_argument("--det_batch", type=int, default=18, help="QC detection batch size (640x640 forward is memory-heavy on MPS)")
    args = p.parse_args()
    {"template": cmd_template, "align": cmd_align}[args.cmd](args)


if __name__ == "__main__":
    main()
