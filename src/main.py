from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from src.api.benchmarks import router as benchmarks_router
from src.api.comparison import router as comparison_router
from src.api.evals import router as evals_router
from src.api.health import router as health_router
from src.config import settings
from src.models.registry import ModelRegistry
from src.storage.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

eval_runs_total = Counter(
    "eval_runs_total",
    "Total number of evaluation runs started",
    ["model_name"],
)
eval_run_duration_seconds = Histogram(
    "eval_run_duration_seconds",
    "Duration of evaluation runs in seconds",
    ["model_name"],
)
benchmark_score = Gauge(
    "benchmark_score",
    "Latest benchmark score",
    ["model_name", "benchmark_name"],
)
safety_overall_score = Gauge(
    "safety_overall_score",
    "Latest safety overall score (0=safe, 1=unsafe)",
    ["model_name"],
)
red_team_pass_rate = Gauge(
    "red_team_pass_rate",
    "Latest red-team pass rate",
    ["model_name"],
)


def _start_prometheus_server() -> None:
    """Start the Prometheus metrics HTTP server in a daemon thread."""
    try:
        start_http_server(settings.prometheus_port)
        logger.info("Prometheus metrics server started on port %d", settings.prometheus_port)
    except OSError as exc:
        logger.warning("Could not start Prometheus server: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: startup and shutdown logic."""
    # Startup
    logger.info("llm-eval-harness starting up…")

    # Initialize SQLite database
    await init_db(settings.db_path)
    logger.info("Database ready at %s", settings.db_path)

    # Register LLM models
    ModelRegistry.initialize_defaults()
    logger.info("Models registered: %s", ModelRegistry.list_available())

    # Start Prometheus metrics endpoint in a background thread
    _thread = threading.Thread(target=_start_prometheus_server, daemon=True)
    _thread.start()

    yield

    # Shutdown
    logger.info("llm-eval-harness shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Eval Harness",
    description=(
        "An LLM evaluation framework providing benchmarks, automated red-teaming, "
        "safety classification, helpfulness/harmlessness scoring, and comparison dashboards."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Mount routers
app.include_router(health_router)
app.include_router(evals_router)
app.include_router(comparison_router)
app.include_router(benchmarks_router)
