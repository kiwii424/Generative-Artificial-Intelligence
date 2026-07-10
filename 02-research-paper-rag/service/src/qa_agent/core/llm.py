"""Prompt construction and OpenRouter LLM invocation."""

from typing import Any, Dict, List

import httpx
from fastapi import HTTPException

from qa_agent.config import get_settings


def build_prompt(question: str, evidence: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    ctx = "\n\n".join(f"[Chunk {e['chunk_id']}] {e['text']}" for e in evidence)
    system = (
        "You are a precise research QA assistant. Answer the question using ONLY "
        "the provided evidence chunks. If the evidence is insufficient, say so. "
        "Keep the answer concise (1-3 sentences) and factual."
    )
    user = f"Evidence:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def call_llm(messages: List[Dict[str, str]]) -> str:
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENROUTER_API_KEY not configured on the server.",
        )
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openrouter_model,
        "messages": messages,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }
    try:
        with httpx.Client(timeout=settings.llm_timeout_sec) as client:
            r = client.post(settings.openrouter_url, json=payload, headers=headers)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e.response.text[:300]}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
