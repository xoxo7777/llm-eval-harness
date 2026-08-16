from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkResult:
    """Result from running a single benchmark."""

    benchmark_name: str
    category: str
    model_name: str
    score: float  # 0.0 to 1.0
    num_questions: int
    num_correct: int
    details: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        if self.num_questions == 0:
            return 0.0
        return self.num_correct / self.num_questions
