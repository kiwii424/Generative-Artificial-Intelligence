"""Offline CLIP-T — exact replica of the official scorer's clip_t path.

open_clip ViT-B-32-quickgelu / openai, its preprocess + tokenizer, fp32, cosine
between normalized image & text embeddings, averaged. The official scorer scores
generated image vs its prompt (prompts come from generate.csv / test.json).

CLI:  python eval_clip.py --image_dir DIR   # scores vs generate.csv prompts by id
"""
import argparse
import glob
import os

import torch
from PIL import Image

import config as C


class CLIPTScorer:
    def __init__(self, device=None):
        import open_clip
        self.device = device or C.get_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            C.CLIP_MODEL, pretrained=C.CLIP_PRETRAINED)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(C.CLIP_MODEL)

    @torch.no_grad()
    def _score(self, images, prompts):
        imgs = torch.stack(images).to(self.device)
        toks = self.tokenizer(prompts).to(self.device)
        ie = self.model.encode_image(imgs)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = self.model.encode_text(toks)
        te = te / te.norm(dim=-1, keepdim=True)
        return (ie * te).sum(-1).float().cpu()

    @torch.no_grad()
    def score_paths(self, image_paths, prompts, batch_size=64, verbose=False):
        out = []
        rng = range(0, len(image_paths), batch_size)
        if verbose:
            from tqdm import tqdm
            rng = tqdm(rng, desc="CLIP-T", ncols=0)
        for i in rng:
            imgs = [self.preprocess(Image.open(p).convert("RGB"))
                    for p in image_paths[i:i + batch_size]]
            out.append(self._score(imgs, prompts[i:i + batch_size]))
        s = torch.cat(out)
        return s.mean().item(), s

    @torch.no_grad()
    def score_pils(self, pil_images, prompts, batch_size=64):
        out = []
        for i in range(0, len(pil_images), batch_size):
            imgs = [self.preprocess(im) for im in pil_images[i:i + batch_size]]
            out.append(self._score(imgs, prompts[i:i + batch_size]))
        s = torch.cat(out)
        return s.mean().item(), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    paths = C.Paths(args.data_root)
    rows = C.load_rows(paths.generate_csv)  # id, animal, object, prompt
    id2prompt = {r["id"]: (r.get("prompt") or C.make_prompt(r["animal"], r["object"])) for r in rows}
    found = {os.path.basename(p): p for p in
             glob.glob(os.path.join(args.image_dir, "**", "*.png"), recursive=True)}
    image_paths, prompts = [], []
    for iid, pr in id2prompt.items():
        if iid not in found:
            raise ValueError(f"missing generated image {iid} in {args.image_dir}")
        image_paths.append(found[iid])
        prompts.append(pr)
    scorer = CLIPTScorer()
    mean, _ = scorer.score_paths(image_paths, prompts, args.batch_size, verbose=True)
    print(f"CLIP-T = {mean:.6f}  ({len(image_paths)} images)  baseline4 >= {C.BASELINE_CLIPT}")


if __name__ == "__main__":
    main()
