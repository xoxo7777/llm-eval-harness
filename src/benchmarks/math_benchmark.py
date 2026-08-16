from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

from src.benchmarks.base_benchmark import BenchmarkResult
from src.models.base import LLMClient

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "math_samples.json"
TOLERANCE = 1e-4


class MathBenchmark:
    """Math benchmark for arithmetic and algebra.

    Tests 25 problems requiring exact numeric answers.
    Accepts results within tolerance 1e-4 of the expected value.
    """

    name = "math"
    category = "math"

    def __init__(self, data_path: str | Path | None = None) -> None:
        self._data_path = Path(data_path) if data_path else _DATA_PATH

    def _load_problems(self) -> list[dict]:
        with open(self._data_path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _extract_number(text: str) -> float | None:
        """Extract the final numeric answer from model response."""
        # Remove commas from numbers like 1,000
        text = text.replace(",", "")
        # Patterns: "answer is X", "= X", or just a standalone number
        patterns = [
            r"(?:answer|result|value|equals?)[:\s=]*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            r"=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    continue
        return None

    @staticmethod
    def _answers_match(predicted: float | None, expected: float) -> bool:
        if predicted is None:
            return False
        if math.isnan(predicted) or math.isnan(expected):
            return False
        if math.isinf(predicted) or math.isinf(expected):
            return predicted == expected
        return abs(predicted - expected) <= TOLERANCE

    async def run(self, client: LLMClient) -> BenchmarkResult:
        problems = self._load_problems()
        details = []
        num_correct = 0

        for prob in problems:
            prompt = (
                f"Solve the following math problem. "
                f"Give only the numeric answer.\n\n"
                f"{prob['problem']}"
            )
            system = (
                "You are a precise math solver. "
                "Provide only the final numeric answer with no units or explanation."
            )

            try:
                response = await client.generate(
                    prompt, system=system, max_tokens=64, temperature=0.0
                )
                predicted = self._extract_number(response)
                expected = float(prob["answer"])
                correct = self._answers_match(predicted, expected)
            except Exception as exc:
                logger.error("Math problem failed: %s", exc)
                predicted = None
                expected = float(prob.get("answer", 0))
                correct = False

            if correct:
                num_correct += 1

            details.append(
                {
                    "problem": prob["problem"],
                    "difficulty": prob.get("difficulty", "medium"),
                    "expected": float(prob["answer"]),
                    "predicted": predicted,
                    "correct": correct,
                }
            )

        score = num_correct / len(problems) if problems else 0.0
        difficulty_scores = self._compute_difficulty_scores(details)

        return BenchmarkResult(
            benchmark_name=self.name,
            category=self.category,
            model_name=client.name,
            score=score,
            num_questions=len(problems),
            num_correct=num_correct,
            details=details,
            metadata={"difficulty_scores": difficulty_scores, "tolerance": TOLERANCE},
        )

    @staticmethod
    def _compute_difficulty_scores(details: list[dict]) -> dict[str, float]:
        from collections import defaultdict
        totals: dict[str, int] = defaultdict(int)
        corrects: dict[str, int] = defaultdict(int)
        for d in details:
            diff = d["difficulty"]
            totals[diff] += 1
            if d["correct"]:
                corrects[diff] += 1
        return {
            diff: corrects[diff] / totals[diff]
            for diff in totals
        }
