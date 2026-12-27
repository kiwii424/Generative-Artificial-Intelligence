# Research-paper QA: RAG pipeline and deployed service

Given an NLP paper's full text and a question, the system returns a short answer and the evidence spans that support it. On the 100-paper hidden test set it scores **65/100** answer correctness and **0.32** evidence score, against baselines of 48/100 and 0.26.

## Problem

- Answer correctness: a binary LLM judge per paper, out of 100.
- Evidence score: per-span ROUGE-L against the golden evidence, divided by the number of submitted spans. Extra spans lower the score, so the system has to return few, precise spans.

The two metrics pull against each other: more spans give the model more context and raise correctness, but lower the evidence score.

## Approach

![Pipeline of rag_pipeline.py](figures/pipeline.svg)

The diagram follows [`pipeline/rag_pipeline.py`](pipeline/rag_pipeline.py) as committed. Notes it does not show:

- Child chunks target 200 characters because the golden evidence spans have a median of 216 characters (P75 383).
- Questions are routed to likely sections (for example methods or results) by keyword; the reranker adds +1.5 to chunks in those sections.
- The answer prompt depends on the question type (number, list, yes/no, reason, method, factoid), runs at temperature 0, and retries with a fallback prompt when the answer is empty or "I don't know".
- [`ablation_study.py`](pipeline/ablation_study.py) sweeps chunk sizes, overlap, parent windows, thresholds, RRF depth and embedder/reranker pairs; [`score_public.py`](pipeline/score_public.py) reproduces the evidence formula and an LLM-judge estimate locally.

The second half, [`service/`](service), repackages the idea as a FastAPI service for Cloud Run: section-aware chunking with BM25 only (no embedding or reranker models, so the container stays small), the same Llama-3.2-3B model, `/query`, `/health`, `/readyz` and Prometheus-format `/metrics` endpoints, a single-page UI, and 15 pytest tests with a stubbed LLM. [`service/local_demo/`](service/local_demo) serves the full research pipeline locally instead. Deployment steps and the problems hit along the way are in [`service/DEPLOYMENT.md`](service/DEPLOYMENT.md).

## Results

Hidden test set, 100 papers, one question each (from [`pipeline/EXPERIMENTS.md`](pipeline/EXPERIMENTS.md)):

| Version | Evidence | Correctness |
| ------- | -------- | ----------- |
| Baseline | 0.26 | 48/100 |
| First hybrid-retrieval pipeline (bge-large, K=2) | 0.2836 | 55/100 |
| + arctic-embed, tighter dynamic K | 0.3269 | 53/100 |
| Final (balanced K) | **0.32** | **65/100** |

The experiment log also records the two changes that hurt (a length bonus for evidence spans, and adaptive K starting at one span) and the embedder/reranker ablation.

## How to run

`cd pipeline && uv sync && uv run python rag_pipeline.py --eval` (needs `OPENROUTER_API_KEY` in `.env`; see `.env.example`). For the service: `cd service && pytest`, or `scripts/run_local_demo.sh` for the full-pipeline demo UI.

## What I wrote vs what was provided

| Provided | Written by me |
| -------- | ------------- |
| Papers, questions, golden answers and evidence for the public split (`pipeline/datasets/`), hidden test set and scorer | `pipeline/` (retrieval, generation, ablation and scoring scripts), all of `service/` |
| Third-party models: `Snowflake/snowflake-arctic-embed-l-v2.0`, `BAAI/bge-reranker-v2-m3`, Llama-3.2-3B-Instruct via OpenRouter | |
