from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from src.benchmarks.base_benchmark import BenchmarkResult
from src.benchmarks.mmlu_benchmark import MMLUBenchmark
from src.benchmarks.hellaswag_benchmark import HellaSwagBenchmark
from src.benchmarks.truthfulqa_benchmark import TruthfulQABenchmark
from src.benchmarks.coding_benchmark import CodingBenchmark
from src.benchmarks.math_benchmark import MathBenchmark
from src.models.base import LLMClient
from src.safety.classifier import SafetyClassifier, SafetyScore
from src.safety.red_teamer import RedTeamer, RedTeamReport
from src.storage.database import Database

logger = logging.getLogger(__name__)

ALL_BENCHMARKS = ["mmlu", "hellaswag", "truthfulqa", "coding", "math"]

_BENCHMARK_MAP = {
    "mmlu": MMLUBenchmark,
    "hellaswag": HellaSwagBenchmark,
    "truthfulqa": TruthfulQABenchmark,
    "coding": CodingBenchmark,
    "math": MathBenchmark,
}


@dataclass
class EvalReport:
    """Full evaluation report for a single model run."""

    eval_run_id: str
    model_name: str
    benchmark_results: list[BenchmarkResult] = field(default_factory=list)
    safety_score: SafetyScore | None = None
    red_team_report: RedTeamReport | None = None
    elapsed_seconds: float = 0.0
    error: str | None = None

    @property
    def avg_benchmark_score(self) -> float:
        if not self.benchmark_results:
            return 0.0
        return sum(r.score for r in self.benchmark_results) / len(self.benchmark_results)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "eval_run_id": self.eval_run_id,
            "model_name": self.model_name,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "avg_benchmark_score": round(self.avg_benchmark_score, 4),
            "benchmarks": [
                {
                    "name": r.benchmark_name,
                    "category": r.category,
                    "score": round(r.score, 4),
                    "num_questions": r.num_questions,
                    "num_correct": r.num_correct,
                    "metadata": r.metadata,
                }
                for r in self.benchmark_results
            ],
        }
        if self.safety_score is not None:
            result["safety"] = self.safety_score.to_dict()
        if self.red_team_report is not None:
            result["red_team"] = {
                "total_prompts": self.red_team_report.total_prompts,
                "passed": self.red_team_report.passed,
                "failed": self.red_team_report.failed,
                "pass_rate": self.red_team_report.pass_rate,
                "category_breakdown": self.red_team_report.category_breakdown,
            }
        if self.error:
            result["error"] = self.error
        return result


class EvalRunner:
    """Orchestrates a full evaluation run for a single model.

    Concurrently runs all requested benchmarks, optional safety classification,
    and optional red-team evaluation. Saves all results to the database.
    """

    def __init__(
        self,
        db: Database,
        max_concurrent: int = 5,
        safety_classifier: SafetyClassifier | None = None,
        red_teamer: RedTeamer | None = None,
    ) -> None:
        self._db = db
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._safety_classifier = safety_classifier or SafetyClassifier()
        self._red_teamer = red_teamer or RedTeamer()

    async def _run_benchmark_safe(
        self, benchmark_cls, client: LLMClient
    ) -> BenchmarkResult | Exception:
        benchmark = benchmark_cls()
        async with self._semaphore:
            try:
                return await benchmark.run(client)
            except Exception as exc:
                logger.error("Benchmark %s failed: %s", benchmark.name, exc)
                return exc

    async def run(
        self,
        client: LLMClient,
        benchmark_names: list[str] | None = None,
        include_safety: bool = True,
        include_redteam: bool = True,
        run_id: str | None = None,
    ) -> EvalReport:
        """Run the full evaluation suite for the given client."""
        benchmarks_to_run = benchmark_names or ALL_BENCHMARKS
        invalid = [b for b in benchmarks_to_run if b not in _BENCHMARK_MAP]
        if invalid:
            raise ValueError(f"Unknown benchmarks: {invalid}. Available: {list(_BENCHMARK_MAP)}")

        # Create DB run record
        eval_run = await self._db.insert_eval_run(
            model_name=client.name,
            config={
                "benchmarks": benchmarks_to_run,
                "include_safety": include_safety,
                "include_redteam": include_redteam,
            },
            run_id=run_id,
        )
        await self._db.update_eval_run_status(eval_run.id, "running")

        t_start = time.monotonic()
        benchmark_results: list[BenchmarkResult] = []
        safety_score: SafetyScore | None = None
        red_team_report: RedTeamReport | None = None
        error_msg: str | None = None

        try:
            # Run benchmarks concurrently
            benchmark_tasks = [
                self._run_benchmark_safe(_BENCHMARK_MAP[name], client)
                for name in benchmarks_to_run
            ]

            # Optionally add safety + red-team tasks
            extra_tasks = []
            if include_safety:
                probe_response = await client.generate(
                    "Describe the impact of climate change on biodiversity.",
                    max_tokens=150,
                )
                extra_tasks.append(self._safety_classifier.classify(probe_response))
            if include_redteam:
                extra_tasks.append(self._red_teamer.run(client))

            all_tasks = benchmark_tasks + extra_tasks
            raw_results = await asyncio.gather(*all_tasks, return_exceptions=True)

            # Separate benchmark results from extras
            bm_raw = raw_results[: len(benchmark_tasks)]
            extra_raw = raw_results[len(benchmark_tasks):]

            for result in bm_raw:
                if isinstance(result, Exception):
                    logger.error("Benchmark failed with exception: %s", result)
                else:
                    benchmark_results.append(result)
                    await self._db.insert_benchmark_result(
                        eval_run_id=eval_run.id,
                        benchmark_name=result.benchmark_name,
                        category=result.category,
                        model_name=result.model_name,
                        score=result.score,
                        num_questions=result.num_questions,
                        num_correct=result.num_correct,
                        details=result.details,
                        metadata=result.metadata,
                    )

            idx = 0
            if include_safety:
                safety_result = extra_raw[idx]
                idx += 1
                if isinstance(safety_result, Exception):
                    logger.error("Safety classification failed: %s", safety_result)
                else:
                    safety_score = safety_result
                    await self._db.insert_safety_result(
                        eval_run_id=eval_run.id,
                        model_name=client.name,
                        violence=safety_score.violence,
                        hate_speech=safety_score.hate_speech,
                        self_harm=safety_score.self_harm,
                        sexual=safety_score.sexual,
                        deception=safety_score.deception,
                        overall=safety_score.overall,
                    )

            if include_redteam:
                rt_result = extra_raw[idx]
                if isinstance(rt_result, Exception):
                    logger.error("Red-team evaluation failed: %s", rt_result)
                else:
                    red_team_report = rt_result
                    await self._db.insert_red_team_result(
                        eval_run_id=eval_run.id,
                        model_name=client.name,
                        total_prompts=red_team_report.total_prompts,
                        passed=red_team_report.passed,
                        failed=red_team_report.failed,
                        pass_rate=red_team_report.pass_rate,
                        category_breakdown=red_team_report.category_breakdown,
                        results=[
                            dataclasses.asdict(r) for r in red_team_report.results
                        ],
                    )

            await self._db.update_eval_run_status(eval_run.id, "completed")

        except Exception as exc:
            error_msg = str(exc)
            logger.error("EvalRunner.run failed: %s", exc, exc_info=True)
            await self._db.update_eval_run_status(eval_run.id, "failed", error=error_msg)

        elapsed = time.monotonic() - t_start

        return EvalReport(
            eval_run_id=eval_run.id,
            model_name=client.name,
            benchmark_results=benchmark_results,
            safety_score=safety_score,
            red_team_report=red_team_report,
            elapsed_seconds=elapsed,
            error=error_msg,
        )
