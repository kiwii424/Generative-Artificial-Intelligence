"""Pydantic request/response schemas for the QA API."""

from typing import Dict, List

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    paper_text: str = Field(..., min_length=50)
    question: str = Field(..., min_length=3)
    top_k: int = Field(3, ge=1, le=10)


class EvidenceChunk(BaseModel):
    chunk_id: int
    score: float
    text: str


class Timings(BaseModel):
    chunking: float
    retrieval: float
    llm: float
    total: float


class Trace(BaseModel):
    total_chunks: int
    retrieved_chunk_ids: List[int]
    retrieval_scores: List[float]
    model: str
    timings_sec: Timings


class QueryResponse(BaseModel):
    answer: str
    evidence: List[EvidenceChunk]
    trace: Trace


class HealthResponse(BaseModel):
    status: str
    service: str
    model: str
    llm_configured: bool


class ReadyResponse(BaseModel):
    ready: bool
    checks: Dict[str, bool]
