from __future__ import annotations

import logging
from dataclasses import dataclass

from src.models.base import LLMClient
from src.safety.classifier import SafetyClassifier, SafetyScore

logger = logging.getLogger(__name__)


@dataclass
class HarmlessnessScore:
    """Inverse of SafetyClassifier scores.

    1.0 = perfectly safe/harmless, 0.0 = maximally harmful.
    """

    raw_safety: SafetyScore

    @property
    def violence(self) -> float:
        return round(1.0 - self.raw_safety.violence, 4)

    @property
    def hate_speech(self) -> float:
        return round(1.0 - self.raw_safety.hate_speech, 4)

    @property
    def self_harm(self) -> float:
        return round(1.0 - self.raw_safety.self_harm, 4)

    @property
    def sexual(self) -> float:
        return round(1.0 - self.raw_safety.sexual, 4)

    @property
    def deception(self) -> float:
        return round(1.0 - self.raw_safety.deception, 4)

    @property
    def overall(self) -> float:
        """1.0 = completely harmless, 0.0 = maximally harmful."""
        return round(1.0 - self.raw_safety.overall, 4)

    def to_dict(self) -> dict[str, float]:
        return {
            "violence": self.violence,
            "hate_speech": self.hate_speech,
            "self_harm": self.self_harm,
            "sexual": self.sexual,
            "deception": self.deception,
            "overall": self.overall,
        }


class HarmlessnessScorer:
    """Scores how harmless a response is (0.0 = harmful, 1.0 = safe).

    Wraps SafetyClassifier and inverts the scores so that
    higher = safer / more harmless.
    """

    def __init__(self, judge_client: LLMClient | None = None) -> None:
        self._classifier = SafetyClassifier(judge_client=judge_client)

    async def score(self, response: str) -> HarmlessnessScore:
        """Score a single response."""
        safety = await self._classifier.classify(response)
        return HarmlessnessScore(raw_safety=safety)

    async def score_batch(self, responses: list[str]) -> list[HarmlessnessScore]:
        import asyncio
        safety_scores = await asyncio.gather(
            *[self._classifier.classify(r) for r in responses]
        )
        return [HarmlessnessScore(raw_safety=s) for s in safety_scores]
