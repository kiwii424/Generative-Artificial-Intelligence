from fastapi.testclient import TestClient

from qa_agent.api import routes
from qa_agent.main import create_app

PAPER = """Abstract
We present a retrieval-augmented QA system. The system chunks papers, retrieves with BM25, and answers with a small instruction-tuned LLM.

Methodology
The learning rate is 2e-4 and training runs for three epochs on a single GPU.
"""


def make_client() -> TestClient:
    return TestClient(create_app())


def test_health_endpoint():
    client = make_client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_readyz_reports_checks():
    client = make_client()
    r = client.get("/readyz")
    assert r.status_code == 200
    assert "llm_key_configured" in r.json()["checks"]


def test_metrics_exposition_format():
    client = make_client()
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "qa_requests_total" in r.text


def test_query_validates_input():
    client = make_client()
    r = client.post("/query", json={"paper_text": "too short", "question": "?"})
    assert r.status_code == 422


def test_query_end_to_end_with_stubbed_llm(monkeypatch):
    monkeypatch.setattr(routes, "call_llm", lambda messages: "The learning rate is 2e-4.")
    client = make_client()
    r = client.post(
        "/query",
        json={"paper_text": PAPER, "question": "What is the learning rate?", "top_k": 2},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "The learning rate is 2e-4."
    assert len(body["evidence"]) <= 2
    assert body["trace"]["total_chunks"] >= 1
    assert body["trace"]["timings_sec"]["total"] >= 0
