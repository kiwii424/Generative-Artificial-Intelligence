"""BM25 retrieval over paper chunks (dependency-free implementation)."""

import math
from collections import Counter
from typing import Any, Dict, List

from qa_agent.config import get_settings
from qa_agent.core.chunking import tokenize


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            for term in set(d):
                df[term] += 1
        self.idf = {
            t: math.log(1 + (self.N - f + 0.5) / (f + 0.5)) for t, f in df.items()
        }

    def score(self, query: List[str]) -> List[float]:
        scores = [0.0] * self.N
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            denom_norm = 1 - self.b + self.b * dl / max(self.avgdl, 1)
            s = 0.0
            for q in query:
                if q not in tf:
                    continue
                idf = self.idf.get(q, 0.0)
                f = tf[q]
                s += idf * (f * (self.k1 + 1)) / (f + self.k1 * denom_norm)
            scores[i] = s
        return scores


def retrieve(chunks: List[str], question: str, top_k: int) -> List[Dict[str, Any]]:
    settings = get_settings()
    tokenized = [tokenize(c) for c in chunks]
    bm25 = BM25(tokenized)
    scores = bm25.score(tokenize(question))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    pool = ranked[: settings.bm25_top_k]
    final = pool[:top_k]
    return [
        {"chunk_id": idx, "score": round(float(sc), 4), "text": chunks[idx]}
        for idx, sc in final
    ]
