# Experiment Log — RAG Pipeline

The experimental progression of the retrieval-augmented QA pipeline, including the negative results. All scores use the official metrics.

- **Evidence score**: `sum(max ROUGE-L(span, golden evidences)) / K`, where `K` is the number of submitted evidence spans. Dividing by `K` rather than by the number of golden evidences means filler spans actively hurt, so the score rewards few precise spans.
- **Answer correctness**: binary LLM-judge verdict per paper, out of 100 over the hidden test set.

A faithfulness constraint applies throughout: the evidence submitted for scoring must be exactly the context shown to the answering LLM. Several experiments below exist to measure the cost of honoring that constraint.

## Score progression (hidden test set)

The final system reaches 65/100 correctness and 0.32 evidence, against baselines of 48/100 and 0.26.

| Version | Evidence | Correctness | Notes |
| --- | --- | --- | --- |
| Baseline | 0.26 | 48/100 | reference baseline |
| Early config (bge-large embedder, K=2) | 0.2836 | 55/100 | first hybrid-retrieval pipeline |
| + arctic-embed, tightened dynamic-K | 0.3269 | 53/100 | precision-leaning config, high evidence |
| Type-aware K | 0.3022 | 50/100 | evidence up on the public split, correctness down |
| Adaptive K expansion | 0.3237 | 44/100 | net negative, see below |
| **Final (balanced K)** | **0.32** | **65/100** | **submitted configuration** |

## What the final configuration does

Sentence-based parent–child chunking sized from the data: golden evidence spans have median 216 / P75 383 characters, so child chunks target 200 chars (max 350) with 2-sentence overlap, and parent windows (~1200 chars) provide reranker and LLM context.

Hybrid retrieval fuses FAISS dense search (`Snowflake/snowflake-arctic-embed-l-v2.0`) and BM25 with Reciprocal Rank Fusion (k=60), then reranks with the `BAAI/bge-reranker-v2-m3` cross-encoder plus section boosting (+1.5 for sections matched by query routing).

Dynamic K selection keeps only positively-scored reranked chunks and cuts on a score gap of 2.0, which targets the `1/K` penalty in the metric directly.

Sentence-level evidence refinement runs before generation: single sentences and sliding windows from the top chunks are re-scored by the cross-encoder, and the best non-overlapping spans (word-overlap dedup at 0.5) become both the submitted evidence and the LLM context, so compliance holds by construction.

Generation guards: question-type classification (number / list / yesno / reason / method / factoid) with type-specific prompts, IDK-recovery retry, empty-answer fallback to the top evidence span, and span-snapping of the answer back to verbatim evidence text.

## Embedder / reranker ablation (public split)

Systematic sweep via `ablation_study.py` over chunk sizes, overlap, parent windows, thresholds, section boost, RRF depth, and model combinations. Top configurations by evidence score at n=100:

| Embedder | Reranker | Evidence (n=100) |
| --- | --- | --- |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | `bge-reranker-v2-m3` | 0.3067 |
| `intfloat/e5-large-v2` | `bge-reranker-v2-m3` | 0.3034 |
| `intfloat/e5-large-v2` | `bge-reranker-base` | 0.2988 |

The arctic-embed + v2-m3 pair won and was adopted. Correct per-model query and passage prefixes mattered (for example `query:` / `passage:` for e5).

## Negative results (kept on purpose)

A length-preference bonus in evidence refinement, on the hypothesis that longer spans overlap golden evidence more, gave evidence 0.2491 and correctness 50, worse on both. The cross-encoder is already well calibrated, so a length bonus just promoted mediocre long spans over short factual ones.

Adaptive K starting at K=1, submitting a single span when the LLM can already answer and expanding one span at a time otherwise, raised evidence by +0.044 on the public split but dropped correctness by 9 papers on the hidden set. The weak-answer detector (a ≥40% content-token grounding check) passed many superficially plausible but wrong K=1 answers. The lesson is that under the faithfulness constraint, K ≥ 2 is the floor: one span rarely carries enough context for a 3B model to answer reliably.

## Reproducing the numbers

```bash
uv sync
uv run python rag_pipeline.py --eval --sample 0   # public split, writes outputs/public.json
uv run python score_public.py outputs/public.json # evidence + LLM-judge correctness
uv run python ablation_study.py --list            # available ablation suites
```
