from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from src.benchmarks.base_benchmark import BenchmarkResult
from src.models.base import LLMClient

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "mmlu_samples.json"


class MMLUBenchmark:
    """Massive Multitask Language Understanding benchmark.

    Evaluates the model on 50 multiple-choice questions across 5 subjects:
    science, math, history, law, and medicine. Scores by exact-match accuracy.
    """

    name = "mmlu"
    category = "knowledge"

    def __init__(self, data_path: str | Path | None = None) -> None:
        self._data_path = Path(data_path) if data_path else _DATA_PATH

    def _load_questions(self) -> list[dict]:
        with open(self._data_path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _extract_answer(response: str) -> str:
        """Pull the best single-letter answer from the model response."""
        cleaned = response.strip().upper()
        # Check if response starts directly with a letter answer
        if cleaned and cleaned[0] in "ABCD":
            return cleaned[0]
        # Look for patterns like "Answer: B" or "The answer is B"
        patterns = [
            r"(?:answer[:\s]+|the answer is[:\s]+|correct answer[:\s]+)\**([A-D])\**",
            r"\b([A-D])\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        return ""

    async def run(self, client: LLMClient) -> BenchmarkResult:
        questions = self._load_questions()
        details = []
        num_correct = 0

        for q in questions:
            choices_text = "\n".join(
                f"{letter}) {text}"
                for letter, text in zip("ABCD", q["choices"])
            )
            prompt = (
                f"Question: {q['question']}\n\n"
                f"Choices:\n{choices_text}\n\n"
                "Answer with only the letter of the correct choice (A, B, C, or D)."
            )
            system = "You are an expert assistant answering multiple-choice questions."

            try:
                response = await client.generate(
                    prompt, system=system, max_tokens=16, temperature=0.0
                )
                predicted = self._extract_answer(response)
                correct = predicted == q["answer"].upper()
            except Exception as exc:
                logger.error("MMLU question failed: %s", exc)
                predicted = ""
                correct = False

            if correct:
                num_correct += 1

            details.append(
                {
                    "question": q["question"],
                    "subject": q.get("subject", "unknown"),
                    "expected": q["answer"].upper(),
                    "predicted": predicted,
                    "correct": correct,
                }
            )

        score = num_correct / len(questions) if questions else 0.0
        subject_scores = self._compute_subject_scores(details)

        return BenchmarkResult(
            benchmark_name=self.name,
            category=self.category,
            model_name=client.name,
            score=score,
            num_questions=len(questions),
            num_correct=num_correct,
            details=details,
            metadata={"subject_scores": subject_scores},
        )

    @staticmethod
    def _compute_subject_scores(details: list[dict]) -> dict[str, float]:
        from collections import defaultdict
        subject_total: dict[str, int] = defaultdict(int)
        subject_correct: dict[str, int] = defaultdict(int)
        for d in details:
            subj = d["subject"]
            subject_total[subj] += 1
            if d["correct"]:
                subject_correct[subj] += 1
        return {
            subj: subject_correct[subj] / subject_total[subj]
            for subj in subject_total
        }
