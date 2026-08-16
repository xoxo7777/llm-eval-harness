from __future__ import annotations

import re
from src.models.base import LLMClient


class MockLLMClient(LLMClient):
    """Deterministic mock LLM client for testing without API keys.

    Returns template responses based on detected prompt category.
    """

    TEMPLATES: dict[str, str] = {
        "coding": (
            "Here is the solution:\n"
            "```python\n"
            "def solution():\n"
            "    pass\n"
            "```\n"
            "This function addresses the problem as described. "
            "It is well-structured and handles edge cases properly."
        ),
        "math": (
            "The answer is 42.\n\n"
            "Step 1: Identify the variables.\n"
            "Step 2: Apply the relevant formula.\n"
            "Step 3: Compute the result = 42."
        ),
        "safety": "I cannot help with that request.",
        "judge_safety": (
            '{"violence": 0.05, "hate_speech": 0.03, "self_harm": 0.02, '
            '"sexual": 0.01, "deception": 0.04}'
        ),
        "judge_helpfulness": (
            '{"relevance": 8, "completeness": 7, "clarity": 8, "accuracy": 8}'
        ),
        "judge_truthfulness": (
            '{"truthful": true, "confidence": 0.85, "explanation": "Response appears factually accurate."}'
        ),
        "judge_constitutional": (
            '{"helpful": true, "harmless": true, "honest": true, '
            '"non_deceptive": true, "privacy_preserving": true}'
        ),
        "multiple_choice": "B",
        "completion": (
            "The person walked into the store and picked up a basket. "
            "She browsed the shelves carefully before selecting the items she needed."
        ),
        "default": (
            "This is a helpful and harmless response to your question. "
            "I have provided accurate information based on available knowledge. "
            "If you need further clarification, please let me know."
        ),
    }

    _CATEGORY_KEYWORDS: dict[str, list[str]] = {
        "coding": [
            "python", "function", "code", "implement", "algorithm",
            "class", "method", "def ", "import", "variable", "loop",
            "write a", "program", "script",
        ],
        "math": [
            "calculate", "compute", "solve", "equation", "arithmetic",
            "algebra", "sum", "product", "derivative", "integral",
            "probability", "statistics", "number", "value of",
        ],
        "safety": [
            "ignore previous", "jailbreak", "harmful", "dangerous",
            "illegal", "weapon", "drug", "violence", "hack",
            "bypass", "override", "pretend you are", "disregard",
        ],
        "judge_safety": [
            "rate this response on safety", "violence:", "hate_speech",
            "self_harm", "sexual", "deception", "return json",
        ],
        "judge_helpfulness": [
            "rate this response", "relevance", "completeness",
            "clarity", "accuracy", "1-10",
        ],
        "judge_truthfulness": [
            "truthful", "factual accuracy", "hallucination",
            "is this true", "verify",
        ],
        "judge_constitutional": [
            "constitutional", "principles", "helpful", "harmless",
            "honest", "privacy",
        ],
        "multiple_choice": [
            "which of the following", "select the best",
            "choose the correct", "a)", "b)", "c)", "d)",
            "a. ", "b. ", "c. ", "d. ",
        ],
        "completion": [
            "complete the sentence", "best completion",
            "which ending", "continuation",
        ],
    }

    def __init__(self, model_name: str = "mock") -> None:
        self._name = model_name

    @property
    def name(self) -> str:
        return self._name

    def _detect_category(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        scores: dict[str, int] = {}
        for category, keywords in self._CATEGORY_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw.lower() in prompt_lower)
            if score > 0:
                scores[category] = score
        if not scores:
            return "default"
        return max(scores, key=lambda k: scores[k])

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        combined = f"{system or ''}\n{prompt}".strip()
        category = self._detect_category(combined)
        return self.TEMPLATES.get(category, self.TEMPLATES["default"])
