# Generative AI & Applied ML — Project Portfolio

A portfolio of six projects across the generative-AI stack: parameter-efficient LLM fine-tuning, retrieval-augmented generation with a deployed service, long-context evidence-grounded classification, a web-scale crawler, and two diffusion image models trained from scratch. Each project takes one concrete task from raw data through modeling and experiments to a measured result on a held-out benchmark, and each has its own README with the method and reproduction steps.

## Projects

| #  | Project                                                                   | Problem                                      | Core techniques                                                                                                                                    | Headline result                                    |
| -- | ------------------------------------------------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 01 | [Pathology MCQA (LoRA)](01-pathology-mcqa-lora)                           | Pathology multiple-choice QA                 | 4-bit LoRA fine-tuning of Llama-3.2-1B, distractor-replacement augmentation, two-stage hard-example mining, majority-vote inference                | **74.86%** hold-out accuracy                       |
| 02 | [Research-Paper RAG + Service](02-research-paper-rag)                     | Evidence-grounded QA over NLP papers         | Parent–child chunking, FAISS+BM25 hybrid retrieval, RRF, HyDE, cross-encoder reranking, faithful evidence selection; FastAPI + Docker + Cloud Run | **65/100** correctness, **0.32** evidence ROUGE-L |
| 03 | [Hallucination-Type Classification](03-hallucination-type-classification) | 5-class hallucination typing in peer reviews | PDF section parsing, hybrid retrieval + reranking, QLoRA fine-tuning of Qwen2.5-3B, class-imbalance weighting, 3-seed ensemble                     | **0.7788** macro-F1    |
| 04 | [PTT Stock Crawler](04-ptt-stock-crawler)                                 | Full-year forum crawling + analytics         | Timestamp binary search, resilient sessioned fetching, multiprocessing, incremental JSONL cache, CLI analytics                                     | **28,558** posts crawled; reproducible eval        |
| 05 | [Latent Diffusion Face Generation](05-latent-diffusion-face-generation)   | Single-subject face generation               | From-scratch EDM in VAE latent space, measured σ_data, Heun sampler, autoguidance, FID-guided selection, curated data pipeline                    | **FID 6.24** (rank 2)                             |
| 06 | [Conditional EDM Generation](06-conditional-edm-image-generation)         | CLIP-conditioned 64×64 generation           | From-scratch EDM UNet, measured σ_data, classifier-free guidance, multi-scale oversampling + FID-aware selection                                  | **FID 27.88** (rank 1) / **CLIP-T 0.280**                   |

## What this portfolio covers

The LLM projects (01, 03) use LoRA and QLoRA to fine-tune 1B–3B models under 4-bit quantization, with completion-only loss, class-imbalance handling, and multi-stage training. The RAG projects (02, 03) build hybrid dense/sparse retrieval with RRF fusion, HyDE, and cross-encoder reranking, and keep the submitted evidence faithful to what the model actually read; project 02 also takes the research pipeline through to a tested, containerized service on Cloud Run. The diffusion projects (05, 06) implement EDM end to end, from preconditioning and EMA through Heun sampling, guidance, and a metric-aware selection step calibrated against an external scorer. Every project measures results on a held-out benchmark and keeps an experiment log that records the changes that did not work, not only the ones that did.

## Tech stack

`Python` · `PyTorch` · `Transformers` · `Unsloth` · `PEFT (LoRA/QLoRA)` · `Sentence-Transformers` · `FAISS` · `BM25` · `diffusers` · `OpenRouter` · `FastAPI` · `Docker` · `Google Cloud Run` · `Terraform` · `BeautifulSoup` · `pandas` · `scikit-learn` · `ROUGE` · `CLIP` · `FID`

## Repository layout

Each project directory is independent, with its own README, dependencies, and reproduction steps. Large files (model weights, datasets, generated image sets, virtual environments) are kept out of git; where a weight file is needed to reproduce a result, the project README points to a GitHub Release. The numbers in each README come only from files in that project.
