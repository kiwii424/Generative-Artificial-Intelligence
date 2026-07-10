"""FastAPI application factory."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from qa_agent import __version__
from qa_agent.api.routes import router
from qa_agent.config import get_settings
from qa_agent.observability.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger = get_logger("qa_agent")
    settings = get_settings()
    logger.info(
        "starting Research QA Agent v%s (model=%s, llm_configured=%s)",
        __version__, settings.openrouter_model, bool(settings.openrouter_api_key),
    )
    yield
    logger.info("shutting down Research QA Agent")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Research QA Agent", version=__version__, lifespan=lifespan)
    if settings.static_dir.exists():
        app.mount(
            "/static", StaticFiles(directory=str(settings.static_dir)), name="static"
        )
    app.include_router(router)
    return app


app = create_app()
