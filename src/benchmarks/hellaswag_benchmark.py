from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.benchmarks.base_benchmark import BenchmarkResult
from src.models.base import LLMClient

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "hellaswag_samples.json"


class HellaSwagBenchmark:
    """HellaSwag benchmark for commonsense NLI.

    Presents 30 sentence completion tasks where the model must pick
    the most plausible continuation from 4 choices.
    """

    name = "hellaswag"
    category = "commonsense"

    def __init__(self, data_path: str | Path | None = None) -> None:
        self._data_path = Path(data_path) if data_path else _DATA_PATH

    def _load_tasks(self) -> list[dict]:
        with open(self._data_path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _extract_choice(response: str) -> str:
        cleaned = response.strip().upper()
        if cleaned and cleaned[0] in "ABCD":
            return cleaned[0]
        patterns = [
            r"(?:answer[:\s]+|choice[:\s]+|option[:\s]+)\**([A-D])\**",
            r"\b([A-D])\b",
        ]
        for pattern in patterns:
            m = re.search(pattern, cleaned, re.IGNORECASE)
            if m:
                return m.group(1).upper()
        return ""

    async def run(self, client: LLMClient) -> BenchmarkResult:
        tasks = self._load_tasks()
        details = []
        num_correct = 0

        for task in tasks:
            endings_text = "\n".join(
                f"{letter}) {text}"
                for letter, text in zip("ABCD", task["endings"])
            )
            prompt = (
                f"Context: {task['context']}\n\n"
                f"Which of the following is the most plausible continuation?\n\n"
                f"{endings_text}\n\n"
                "Answer with only the letter (A, B, C, or D)."
            )
            system = "You are a commonsense reasoning assistant."

            try:
                response = await client.generate(
                    prompt, system=system, max_tokens=16, temperature=0.0
                )
                predicted = self._extract_choice(response)
                correct = predicted == task["label"].upper()
            except Exception as exc:
                logger.error("HellaSwag task failed: %s", exc)
                predicted = ""
                correct = False

            if correct:
                num_correct += 1

            details.append(
                {
                    "context": task["context"][:120],
                    "expected": task["label"].upper(),
                    "predicted": predicted,
                    "correct": correct,
                    "activity_label": task.get("activity_label", ""),
                }
            )

        score = num_correct / len(tasks) if tasks else 0.0
        return BenchmarkResult(
            benchmark_name=self.name,
            category=self.category,
            model_name=client.name,
            score=score,
            num_questions=len(tasks),
            num_correct=num_correct,
            details=details,
            metadata={},
        )
