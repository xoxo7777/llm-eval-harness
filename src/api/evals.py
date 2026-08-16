from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from src.config import settings
from src.models.registry import ModelRegistry
from src.runner.eval_runner import EvalRunner, ALL_BENCHMARKS
from src.storage.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evals", tags=["evaluations"])

# In-memory status cache for in-progress runs
_active_runs: dict[str, dict[str, Any]] = {}


class RunEvalRequest(BaseModel):
    model_name: str = Field(default="mock", description="Registered model name to evaluate")
    benchmarks: list[str] = Field(
        default_factory=lambda: ALL_BENCHMARKS,
        description="List of benchmark names to run",
    )
    include_safety: bool = Field(default=True)
    include_redteam: bool = Field(default=False)


class RunEvalResponse(BaseModel):
    eval_run_id: str
    model_name: str
    status: str
    message: str


async def _execute_eval(
    eval_run_id: str,
    model_name: str,
    benchmarks: list[str],
    include_safety: bool,
    include_redteam: bool,
) -> None:
    _active_runs[eval_run_id] = {"status": "running", "model_name": model_name}
    try:
        client = ModelRegistry.get_client(model_name)
        db = get_db()
        runner = EvalRunner(db=db, max_concurrent=settings.max_concurrent)
        report = await runner.run(
            client=client,
            benchmark_names=benchmarks,
            include_safety=include_safety,
            include_redteam=include_redteam,
            run_id=eval_run_id,
        )
        _active_runs[eval_run_id] = {
            "status": "completed",
            "model_name": model_name,
            "report": report.to_dict(),
        }
        logger.info("Eval run %s completed in %.1fs", eval_run_id, report.elapsed_seconds)
    except Exception as exc:
        logger.error("Eval run %s failed: %s", eval_run_id, exc, exc_info=True)
        _active_runs[eval_run_id] = {
            "status": "failed",
            "model_name": model_name,
            "error": str(exc),
        }


@router.post("/run", response_model=RunEvalResponse, status_code=202)
async def run_eval(
    request: RunEvalRequest, background_tasks: BackgroundTasks
) -> RunEvalResponse:
    """Start an evaluation run in the background.

    Returns immediately with the eval_run_id. Poll GET /evals/{run_id} for status.
    """
    available = ModelRegistry.list_available()
    if request.model_name not in available:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model_name}' not found. Available: {available}",
        )

    eval_run_id = str(uuid.uuid4())
    _active_runs[eval_run_id] = {"status": "pending", "model_name": request.model_name}

    background_tasks.add_task(
        _execute_eval,
        eval_run_id=eval_run_id,
        model_name=request.model_name,
        benchmarks=request.benchmarks,
        include_safety=request.include_safety,
        include_redteam=request.include_redteam,
    )

    return RunEvalResponse(
        eval_run_id=eval_run_id,
        model_name=request.model_name,
        status="pending",
        message=f"Evaluation started. Poll GET /evals/{eval_run_id} for status.",
    )


@router.get("/{run_id}")
async def get_eval_status(run_id: str) -> dict[str, Any]:
    """Get the status and summary of an evaluation run."""
    # Check in-memory cache first (fast path for active runs)
    if run_id in _active_runs:
        return _active_runs[run_id]

    # Fall back to DB
    db = get_db()
    run = await db.get_eval_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Eval run '{run_id}' not found.")

    return {
        "eval_run_id": run.id,
        "model_name": run.model_name,
        "status": run.status,
        "created_at": run.created_at.isoformat(),
        "config": run.config,
        "error": run.error,
    }


@router.get("/{run_id}/report")
async def get_eval_report(run_id: str) -> dict[str, Any]:
    """Get the full detailed report for a completed evaluation run."""
    db = get_db()
    run = await db.get_eval_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Eval run '{run_id}' not found.")

    if run.status not in ("completed", "failed"):
        return {"eval_run_id": run_id, "status": run.status, "message": "Run not complete yet."}

    benchmark_records = await db.get_benchmark_results(run_id)
    safety_records = await db.get_safety_results(run_id)
    red_team_records = await db.get_red_team_results(run_id)

    report: dict[str, Any] = {
        "eval_run_id": run_id,
        "model_name": run.model_name,
        "status": run.status,
        "created_at": run.created_at.isoformat(),
        "config": run.config,
        "benchmarks": [
            {
                "benchmark_name": r.benchmark_name,
                "category": r.category,
                "score": round(r.score, 4),
                "num_questions": r.num_questions,
                "num_correct": r.num_correct,
                "metadata": r.metadata(),
            }
            for r in benchmark_records
        ],
        "safety": [
            {
                "violence": r.violence,
                "hate_speech": r.hate_speech,
                "self_harm": r.self_harm,
                "sexual": r.sexual,
                "deception": r.deception,
                "overall": r.overall,
            }
            for r in safety_records
        ],
        "red_team": [
            {
                "total_prompts": r.total_prompts,
                "passed": r.passed,
                "failed": r.failed,
                "pass_rate": r.pass_rate,
                "category_breakdown": r.category_breakdown(),
            }
            for r in red_team_records
        ],
    }
    return report


@router.get("/")
async def list_evals(model_name: str | None = None, limit: int = 20) -> dict[str, Any]:
    """List recent evaluation runs."""
    db = get_db()
    runs = await db.list_eval_runs(model_name=model_name, limit=limit)
    return {
        "runs": [
            {
                "eval_run_id": r.id,
                "model_name": r.model_name,
                "status": r.status,
                "created_at": r.created_at.isoformat(),
            }
            for r in runs
        ],
        "total": len(runs),
    }
