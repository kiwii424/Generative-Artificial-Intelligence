# Research-Paper QA — RAG Pipeline & Deployed Service

A retrieval-augmented QA system over NLP research papers, taken from a research script to a deployed service. Given a paper's full text and a question, it returns a short answer together with the exact evidence spans that support it, under one rule I held throughout: the evidence I submit for scoring is exactly the context the model saw. Nothing extra is shown to the LLM behind the scenes.

The project has two halves that share the same lineage:


|            | `pipeline/` — research system                                            | `service/` — deployed service             |
| ---------- | ------------------------------------------------------------------------- | ------------------------------------------ |
| Goal       | maximize evidence ROUGE-L and answer correctness on a hidden benchmark    | serve interactive QA over any pasted paper |
| Retrieval  | FAISS dense (arctic-embed) + BM25 + RRF + cross-encoder reranking         | dependency-free BM25                       |
| Generation | Llama-3.2-3B-Instruct via OpenRouter, type-aware prompting, span snapping | same model, one grounded prompt            |
| Extras     | ablation runner, self-scoring harness, experiment log                     | FastAPI, tests, Docker, Cloud Run, metrics |
| Latency    | ~3 s/query after ~30 s model warm-up                                      | < 1 s/query, scales to zero                |

## Results

On the hidden test set (100 papers, one question each), the final system reaches correctness 65/100 from a binary LLM judge and evidence score 0.32, against baselines of 48/100 and 0.26. The evidence metric is per-span ROUGE-L divided by the number of submitted spans, so padding the answer with extra spans lowers the score; the gain comes from returning few precise spans rather than more of them.

Correctness and evidence trade off against each other. Retrieving more spans per question gives the model more context and lifts correctness, but lowers evidence because the score divides by span count. The reported configuration sits at the balance point I found best; [`pipeline/EXPERIMENTS.md`](pipeline/EXPERIMENTS.md) has the full progression and the settings that pushed each metric the other way.

## Research pipeline (`pipeline/`)

`rag_pipeline.py` is a single file with four stages:

1. `DocumentProcessor` parses `full_text` into sections, then does sentence-based parent–child chunking. Child chunks are about 200 characters, sized to the golden-evidence length distribution (median 216), and each keeps a ~1,200-char parent window for the reranker and the LLM.
2. `Retriever` runs per-paper hybrid retrieval: FAISS dense search (`Snowflake/snowflake-arctic-embed-l-v2.0`) plus BM25, with query variants and HyDE, fused by Reciprocal Rank Fusion, reranked by `BAAI/bge-reranker-v2-m3` with section boosting, and cut by a dynamic-K rule. A final refinement step re-scores individual sentences and sliding windows to produce the smallest precise spans.
3. `Generator` classifies the question type (number, list, yesno, reason, method, factoid), prompts accordingly at temperature 0, cleans the answer, retries on "I don't know", and snaps the answer back to verbatim evidence text.
4. `RAGPipeline` runs chunk → index → route → retrieve → refine → generate per paper, with per-stage logging.

Around the pipeline:

- `ablation_study.py` sweeps chunk sizes, overlap, parent windows, reranker thresholds, RRF depth, and embedder/reranker pairs, each run as an isolated subprocess.
- `score_public.py` reproduces the official evidence formula locally and adds an LLM-judge correctness estimate.
- [`EXPERIMENTS.md`](pipeline/EXPERIMENTS.md) is the experiment log, including the two changes that hurt (a length-bias bonus, and adaptive K starting at 1) and why.

```bash
cd pipeline
uv sync
cp .env.example .env                    # add your OpenRouter key
uv run python rag_pipeline.py --eval    # evaluate on the public split
uv run python score_public.py outputs/public.json
```

## Deployed service (`service/`)

The same idea, restructured from the research monolith into a tested, containerized package:

```
service/
├── src/qa_agent/
│   ├── core/          # chunking, BM25 retrieval, LLM client
│   ├── api/           # FastAPI routes + pydantic schemas
│   ├── observability/ # structured logging, Prometheus-format /metrics
│   ├── config.py      # env-driven settings
│   └── main.py        # app factory
├── tests/             # 15 pytest tests (chunking, retrieval, API with a stubbed LLM)
├── static/            # single-page web UI
├── local_demo/        # FastAPI wrapper that serves the full research pipeline locally
├── scripts/           # local run + Cloud Run deploy scripts
├── Dockerfile
└── DEPLOYMENT.md      # Cloud Run deployment notes
```

The cloud service keeps the section-aware chunker but replaces dense retrieval with a dependency-free BM25, so the image is small and cold-starts fast on Cloud Run's scale-to-zero tier. The full pipeline (embedder + reranker + HyDE) runs as a local demo with live per-stage streaming logs under `local_demo/`.

```bash
cd service
pip install -e ".[dev]"
pytest                                   # 15 tests, no network needed
OPENROUTER_API_KEY=sk-... uvicorn qa_agent.main:app --port 8080
# or: scripts/run_local_demo.sh          # full-pipeline demo UI
# or: scripts/deploy_cloud.sh            # build + push + deploy to Cloud Run
```

Endpoints: `POST /query` (answer, evidence, per-stage timings), `/health`, `/readyz`, `/metrics` (Prometheus text), and `/` for the web UI.

## Datasets

`pipeline/datasets/` holds the QA data: papers with `full_text` and questions, with golden answers and evidence spans on the public split, in a Kaggle-style public/private arrangement, plus a submission-format sample.
