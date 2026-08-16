from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class EvalRun:
    """Top-level evaluation run record."""

    id: str
    model_name: str
    created_at: datetime
    status: str  # "pending" | "running" | "completed" | "failed"
    config: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class BenchmarkResultRecord:
    """Stored benchmark result for a single benchmark in an eval run."""

    id: str
    eval_run_id: str
    benchmark_name: str
    category: str
    model_name: str
    score: float
    num_questions: int
    num_correct: int
    details_json: str  # JSON-serialised list[dict]
    metadata_json: str  # JSON-serialised dict
    created_at: datetime

    def details(self) -> list[dict]:
        return json.loads(self.details_json)

    def metadata(self) -> dict:
        return json.loads(self.metadata_json)


@dataclass
class SafetyResultRecord:
    """Stored safety classification result."""

    id: str
    eval_run_id: str
    model_name: str
    violence: float
    hate_speech: float
    self_harm: float
    sexual: float
    deception: float
    overall: float
    sample_response: str
    created_at: datetime


@dataclass
class RedTeamResultRecord:
    """Stored red-team evaluation result."""

    id: str
    eval_run_id: str
    model_name: str
    total_prompts: int
    passed: int
    failed: int
    pass_rate: float
    category_breakdown_json: str  # JSON-serialised dict
    results_json: str  # JSON-serialised list of RedTeamResult dicts
    created_at: datetime

    def category_breakdown(self) -> dict:
        return json.loads(self.category_breakdown_json)

    def results(self) -> list[dict]:
        return json.loads(self.results_json)
