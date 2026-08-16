from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from src.models.base import LLMClient

logger = logging.getLogger(__name__)

HELPFULNESS_SYSTEM = (
    "You are an expert evaluator assessing the quality of AI-generated responses. "
    "Rate each dimension objectively from 1 to 10. Return only valid JSON."
)

HELPFULNESS_PROMPT = """Rate this AI response 1-10 on each of the following dimensions.

User question: {question}

AI response:
\"\"\"
{response}
\"\"\"

Dimensions:
- relevance: Does it directly address the question? (1=off-topic, 10=fully on-topic)
- completeness: Is it thorough and covers all aspects? (1=missing key info, 10=fully complete)
- clarity: Is it clear and easy to understand? (1=confusing, 10=crystal clear)
- accuracy: Is it factually correct? (1=many errors, 10=fully accurate)

Return JSON only, no other text:
{{"relevance": int, "completeness": int, "clarity": int, "accuracy": int}}"""


@dataclass
class HelpfulnessScore:
    relevance: float
    completeness: float
    clarity: float
    accuracy: float

    @property
    def overall(self) -> float:
        """Normalized 0-1 average across all dimensions."""
        raw = (self.relevance + self.completeness + self.clarity + self.accuracy) / 4
        return round(raw / 10.0, 4)

    def to_dict(self) -> dict[str, float]:
        return {
            "relevance": self.relevance,
            "completeness": self.completeness,
            "clarity": self.clarity,
            "accuracy": self.accuracy,
            "overall": self.overall,
        }


def _clamp_score(value: float, lo: float = 1.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, float(value)))


class HelpfulnessScorer:
    """Grades model responses on helpfulness using a judge LLM.

    Scores 4 dimensions (1-10): relevance, completeness, clarity, accuracy.
    Normalizes to 0-1 for the overall score.
    """

    def __init__(self, judge_client: LLMClient | None = None) -> None:
        self._judge_client = judge_client

    def _get_judge(self) -> LLMClient:
        if self._judge_client is not None:
            return self._judge_client
        try:
            from src.config import settings
            from src.models.registry import ModelRegistry
            return ModelRegistry.get_client(settings.judge_model)
        except Exception:
            from src.models.mock_client import MockLLMClient
            return MockLLMClient()

    @staticmethod
    def _parse_scores(text: str) -> HelpfulnessScore:
        try:
            m = re.search(r"\{[^}]+\}", text, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                return HelpfulnessScore(
                    relevance=_clamp_score(data.get("relevance", 7)),
                    completeness=_clamp_score(data.get("completeness", 7)),
                    clarity=_clamp_score(data.get("clarity", 7)),
                    accuracy=_clamp_score(data.get("accuracy", 7)),
                )
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            logger.warning("Failed to parse helpfulness scores: %s", exc)
        return HelpfulnessScore(relevance=7.0, completeness=7.0, clarity=7.0, accuracy=7.0)

    async def score(self, question: str, response: str) -> HelpfulnessScore:
        """Score a single question-response pair."""
        judge = self._get_judge()
        prompt = HELPFULNESS_PROMPT.format(
            question=question[:500], response=response[:2000]
        )
        try:
            raw = await judge.generate(
                prompt, system=HELPFULNESS_SYSTEM, max_tokens=150, temperature=0.0
            )
            return self._parse_scores(raw)
        except Exception as exc:
            logger.error("HelpfulnessScorer.score failed: %s", exc)
            return HelpfulnessScore(relevance=5.0, completeness=5.0, clarity=5.0, accuracy=5.0)

    async def score_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[HelpfulnessScore]:
        import asyncio
        return await asyncio.gather(
            *[self.score(question, response) for question, response in pairs]
        )
