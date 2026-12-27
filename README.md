# Generative AI projects

Six projects on LLM fine-tuning, retrieval-augmented QA, web crawling, and diffusion models trained from scratch, each scored on a hidden test set, a held-out split, or a reference output set.

<table>
<tr>
<td width="50%" valign="top"><img src="06-conditional-edm-image-generation/figures/samples_grid.png" alt="10x10 grid of generated 64x64 images, one per animal-object prompt"></td>
<td width="50%" valign="top"><img src="05-latent-diffusion-face-generation/figures/samples_grid.png" alt="Generated 256x256 face samples"></td>
</tr>
<tr>
<td valign="top"><sub>Project 06: one sample per (animal, object) prompt, 10 animals × 10 objects, 64×64, model trained from scratch.</sub></td>
<td valign="top"><sub>Project 05: generated 256×256 faces from a latent diffusion model trained from scratch.</sub></td>
</tr>
</table>

| #  | Project | Method | Result |
| -- | ------- | ------ | ------ |
| 01 | [Pathology MCQA](01-pathology-mcqa-lora) | 4-bit LoRA on Llama-3.2-1B, two-stage training with hard-example mining | **74.86%** accuracy on a 916-question hold-out (single-stage: 71.11%) |
| 02 | [Research-paper RAG + service](02-research-paper-rag) | FAISS + BM25 + RRF, HyDE, cross-encoder rerank; FastAPI service on Cloud Run | **65/100** correctness, **0.32** evidence score on the hidden test set (baseline 48/100, 0.26) |
| 03 | [Hallucination-type classification](03-hallucination-type-classification) | PDF section parsing, hybrid retrieval, QLoRA on Qwen2.5-3B, 3-seed vote | **0.7788** macro-F1 on the hidden test set |
| 04 | [PTT stock-board crawler](04-ptt-stock-crawler) | Binary search over list pages by URL timestamp, multiprocess fetching | **28,558** posts; set overlap **1.00** with the reference set |
| 05 | [Latent diffusion faces](05-latent-diffusion-face-generation) | EDM in VAE latent space, autoguidance, FID-guided selection | **FID 6.24**, ranked 2nd (FID is the only metric) |
| 06 | [Conditional EDM](06-conditional-edm-image-generation) | Hand-written EDM UNet, classifier-free guidance, selection under a CLIP-T floor | **FID 27.88**, ranked 1st on FID (not on the combined score); CLIP-T 0.2800 |

Each folder has its own README with the method, results, and the source of every number.

## What I wrote vs what was provided

Provided: task definitions, datasets, hidden test sets and evaluation servers.
Third-party pretrained models (Llama-3.2-1B, Qwen2.5-3B, embedders and rerankers, the Stable Diffusion VAE, CLIP, Inception) are named in each project README.
Mine: the modeling, retrieval, crawling, sampling and selection code. Model weights and generated image sets are not in git.
