from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.models.registry import ModelRegistry
from src.runner.comparison_runner import ComparisonRunner
from src.runner.eval_runner import ALL_BENCHMARKS
from src.storage.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evals", tags=["comparisons"])


class CompareRequest(BaseModel):
    models: list[str] = Field(
        min_length=2,
        description="List of model names to compare (at least 2)",
    )
    benchmarks: list[str] = Field(
        default_factory=lambda: ALL_BENCHMARKS,
        description="Benchmarks to run for comparison",
    )
    include_safety: bool = Field(default=True)
    include_redteam: bool = Field(default=False)


@router.post("/compare")
async def compare_models(request: CompareRequest) -> dict[str, Any]:
    """Run the same benchmark suite on multiple models and return a comparison report.

    Note: This endpoint is synchronous (waits for completion).
    For large benchmark suites, prefer running /evals/run per model and comparing manually.
    """
    available = ModelRegistry.list_available()
    unknown = [m for m in request.models if m not in available]
    if unknown:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown models: {unknown}. Available: {available}",
        )

    clients = [ModelRegistry.get_client(m) for m in request.models]
    db = get_db()
    runner = ComparisonRunner(db=db)

    comparison = await runner.run(
        clients=clients,
        benchmark_names=request.benchmarks,
        include_safety=request.include_safety,
        include_redteam=request.include_redteam,
    )

    return comparison.to_dict()
