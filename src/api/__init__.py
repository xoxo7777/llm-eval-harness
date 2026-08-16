from src.api.evals import router as evals_router
from src.api.comparison import router as comparison_router
from src.api.benchmarks import router as benchmarks_router
from src.api.health import router as health_router

__all__ = [
    "evals_router",
    "comparison_router",
    "benchmarks_router",
    "health_router",
]
