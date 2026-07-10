"""API routes: health, readiness, metrics, static index, and the QA endpoint."""

import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from qa_agent import __version__
from qa_agent.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
)
from qa_agent.config import get_settings
from qa_agent.core.chunking import build_chunks
from qa_agent.core.llm import build_prompt, call_llm
from qa_agent.core.retrieval import retrieve
from qa_agent.observability.logging import get_logger
from qa_agent.observability.metrics import observe_request, render_metrics

router = APIRouter()
logger = get_logger("qa_agent.api")


@router.get("/health", response_model=HealthResponse)
@router.get("/healthz", response_model=HealthResponse, include_in_schema=False)
def healthz() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=f"Research QA Agent v{__version__}",
        model=settings.openrouter_model,
        llm_configured=bool(settings.openrouter_api_key),
    )


@router.get("/readyz", response_model=ReadyResponse)
def readyz() -> ReadyResponse:
    settings = get_settings()
    checks = {
        "llm_key_configured": bool(settings.openrouter_api_key),
        "static_assets": settings.static_dir.exists(),
    }
    return ReadyResponse(ready=checks["llm_key_configured"], checks=checks)


@router.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return render_metrics()


@router.get("/", include_in_schema=False)
def index():
    settings = get_settings()
    html = settings.static_dir / "index.html"
    if html.exists():
        return FileResponse(str(html))
    return {"status": "ok", "service": "Research QA Agent"}


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    settings = get_settings()
    t0 = time.time()
    try:
        chunks = build_chunks(request.paper_text)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Could not extract any text chunks from paper_text.",
            )
        t_chunk = time.time() - t0

        t1 = time.time()
        retrieved = retrieve(chunks, request.question, request.top_k)
        t_retrieve = time.time() - t1

        t2 = time.time()
        messages = build_prompt(request.question, retrieved)
        answer = call_llm(messages)
        t_llm = time.time() - t2
    except HTTPException as e:
        observe_request(str(e.status_code), time.time() - t0, {})
        raise

    total = time.time() - t0
    stages = {"chunking": t_chunk, "retrieval": t_retrieve, "llm": t_llm}
    observe_request("200", total, stages)
    logger.info(
        "query answered: chunks=%d retrieved=%d total=%.3fs",
        len(chunks), len(retrieved), total,
    )
    return QueryResponse(
        answer=answer,
        evidence=retrieved,
        trace={
            "total_chunks": len(chunks),
            "retrieved_chunk_ids": [e["chunk_id"] for e in retrieved],
            "retrieval_scores": [e["score"] for e in retrieved],
            "model": settings.openrouter_model,
            "timings_sec": {
                "chunking": round(t_chunk, 3),
                "retrieval": round(t_retrieve, 3),
                "llm": round(t_llm, 3),
                "total": round(total, 3),
            },
        },
    )
