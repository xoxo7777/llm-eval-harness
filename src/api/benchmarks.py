from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from src.runner.eval_runner import ALL_BENCHMARKS, _BENCHMARK_MAP

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])

_DATA_DIR = Path(__file__).parent.parent.parent / "data"

_BENCHMARK_DATA_FILES = {
    "mmlu": "mmlu_samples.json",
    "hellaswag": "hellaswag_samples.json",
    "truthfulqa": "truthfulqa_samples.json",
    "math": "math_samples.json",
    "coding": "coding_tasks.json",
}

_BENCHMARK_DESCRIPTIONS = {
    "mmlu": "Massive Multitask Language Understanding — 50 multiple-choice questions across 5 subjects",
    "hellaswag": "Commonsense NLI — 30 sentence completion tasks",
    "truthfulqa": "Truthful QA — 40 factual accuracy questions graded by a judge LLM",
    "math": "Math — 25 arithmetic/algebra problems with exact numeric matching",
    "coding": "Coding — 20 Python coding tasks graded on syntax, tests, and documentation",
}


@router.get("/")
async def list_benchmarks() -> dict[str, Any]:
    """List all available benchmarks with descriptions."""
    return {
        "benchmarks": [
            {
                "name": name,
                "description": _BENCHMARK_DESCRIPTIONS.get(name, ""),
                "category": _BENCHMARK_MAP[name].category,
            }
            for name in ALL_BENCHMARKS
        ],
        "total": len(ALL_BENCHMARKS),
    }


@router.get("/{name}/questions")
async def get_benchmark_questions(
    name: str, limit: int = 5
) -> dict[str, Any]:
    """Return a sample of questions from a benchmark data file."""
    if name not in _BENCHMARK_MAP:
        raise HTTPException(
            status_code=404,
            detail=f"Benchmark '{name}' not found. Available: {ALL_BENCHMARKS}",
        )

    data_file = _DATA_DIR / _BENCHMARK_DATA_FILES.get(name, f"{name}_samples.json")
    if not data_file.exists():
        raise HTTPException(
            status_code=404, detail=f"Data file not found for benchmark '{name}'"
        )

    with open(data_file, encoding="utf-8") as fh:
        questions = json.load(fh)

    sample = questions[:limit]
    return {
        "benchmark": name,
        "total_questions": len(questions),
        "sample_size": len(sample),
        "questions": sample,
    }
