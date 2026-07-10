"""Service configuration, read once from environment variables."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "")
    )
    openrouter_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct"
        )
    )
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"

    # Chunking
    child_target_chars: int = 220
    child_max_chars: int = 420
    sentence_overlap: int = 1

    # Retrieval
    bm25_top_k: int = 20
    final_k: int = 3

    # Generation
    llm_temperature: float = 0.2
    llm_max_tokens: int = 400
    llm_timeout_sec: float = 60.0

    static_dir: Path = Path(__file__).resolve().parent.parent.parent / "static"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
