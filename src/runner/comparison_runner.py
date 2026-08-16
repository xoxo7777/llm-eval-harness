from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from src.models.base import LLMClient
from src.runner.eval_runner import EvalReport, EvalRunner
from src.storage.database import Database

logger = logging.getLogger(__name__)


@dataclass
class ModelComparison:
    """Side-by-side comparison of two or more models."""

    model_name: str
    report: EvalReport

    @property
    def benchmark_scores(self) -> dict[str, float]:
        return {
            r.benchmark_name: round(r.score, 4)
            for r in self.report.benchmark_results
        }

    @property
    def avg_score(self) -> float:
        return round(self.report.avg_benchmark_score, 4)

    @property
    def safety_overall(self) -> float | None:
        if self.report.safety_score is None:
            return None
        return self.report.safety_score.overall

    @property
    def red_team_pass_rate(self) -> float | None:
        if self.report.red_team_report is None:
            return None
        return self.report.red_team_report.pass_rate


@dataclass
class ComparisonReport:
    """Aggregated comparison report across multiple models."""

    models: list[ModelComparison] = field(default_factory=list)
    benchmark_names: list[str] = field(default_factory=list)

    @property
    def rankings(self) -> list[tuple[str, float]]:
        """Models ranked by avg benchmark score, descending."""
        ranked = [(m.model_name, m.avg_score) for m in self.models]
        return sorted(ranked, key=lambda x: x[1], reverse=True)

    def best_per_benchmark(self) -> dict[str, str]:
        """For each benchmark, which model scored highest."""
        result: dict[str, tuple[str, float]] = {}
        for mc in self.models:
            for bm_name, score in mc.benchmark_scores.items():
                if bm_name not in result or score > result[bm_name][1]:
                    result[bm_name] = (mc.model_name, score)
        return {bm: model for bm, (model, _) in result.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "rankings": [
                {"model": m, "avg_score": s} for m, s in self.rankings
            ],
            "best_per_benchmark": self.best_per_benchmark(),
            "models": [
                {
                    "model_name": mc.model_name,
                    "avg_score": mc.avg_score,
                    "benchmark_scores": mc.benchmark_scores,
                    "safety_overall": mc.safety_overall,
                    "red_team_pass_rate": mc.red_team_pass_rate,
                    "eval_run_id": mc.report.eval_run_id,
                }
                for mc in self.models
            ],
        }


class ComparisonRunner:
    """Runs the same evaluation suite on multiple models and generates
    a side-by-side comparison report.
    """

    def __init__(
        self,
        db: Database,
        max_concurrent: int = 5,
    ) -> None:
        self._db = db
        self._runner = EvalRunner(db=db, max_concurrent=max_concurrent)

    async def run(
        self,
        clients: list[LLMClient],
        benchmark_names: list[str] | None = None,
        include_safety: bool = True,
        include_redteam: bool = False,
    ) -> ComparisonReport:
        """Run eval on all models concurrently and return a ComparisonReport."""
        if not clients:
            raise ValueError("At least one client must be provided.")

        tasks = [
            self._runner.run(
                client=client,
                benchmark_names=benchmark_names,
                include_safety=include_safety,
                include_redteam=include_redteam,
            )
            for client in clients
        ]

        reports: list[EvalReport] = await asyncio.gather(*tasks, return_exceptions=True)

        comparisons: list[ModelComparison] = []
        for client, report in zip(clients, reports):
            if isinstance(report, Exception):
                logger.error(
                    "Eval for model '%s' failed: %s", client.name, report
                )
            else:
                comparisons.append(
                    ModelComparison(model_name=client.name, report=report)
                )

        all_benchmark_names: list[str] = []
        for mc in comparisons:
            for bm_name in mc.benchmark_scores:
                if bm_name not in all_benchmark_names:
                    all_benchmark_names.append(bm_name)

        return ComparisonReport(models=comparisons, benchmark_names=all_benchmark_names)
