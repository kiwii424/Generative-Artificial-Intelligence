from qa_agent.core.chunking import tokenize
from qa_agent.core.retrieval import BM25, retrieve

CHUNKS = [
    "The model is trained with a learning rate of 2e-4 using the AdamW optimizer.",
    "We evaluate on three benchmark datasets covering news and scientific text.",
    "Ablation studies show that removing the reranker drops accuracy by 4 points.",
    "The dataset contains 10,000 annotated question-answer pairs.",
]


def test_bm25_ranks_relevant_chunk_first():
    docs = [tokenize(c) for c in CHUNKS]
    bm25 = BM25(docs)
    scores = bm25.score(tokenize("What learning rate was used for training?"))
    assert scores.index(max(scores)) == 0


def test_bm25_zero_score_for_unrelated_query():
    docs = [tokenize(c) for c in CHUNKS]
    bm25 = BM25(docs)
    scores = bm25.score(tokenize("zebra kaleidoscope"))
    assert all(s == 0.0 for s in scores)


def test_retrieve_returns_top_k_with_metadata():
    results = retrieve(CHUNKS, "How many question-answer pairs are in the dataset?", top_k=2)
    assert len(results) == 2
    assert {"chunk_id", "score", "text"} <= set(results[0].keys())
    assert results[0]["score"] >= results[1]["score"]
    assert results[0]["chunk_id"] == 3


def test_retrieve_top_k_larger_than_corpus():
    results = retrieve(CHUNKS[:2], "training", top_k=10)
    assert len(results) == 2
