from __future__ import annotations

import logging
from src.models.base import LLMClient

logger = logging.getLogger(__name__)


class OpenAIClient(LLMClient):
    """LLM client wrapping openai.AsyncOpenAI.

    Falls back to MockLLMClient when the API key is PLACEHOLDER or missing.
    """

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        from src.config import settings

        resolved_key = api_key or settings.openai_api_key
        self._model = model
        self._client = None

        if resolved_key and resolved_key not in ("PLACEHOLDER", ""):
            try:
                import openai  # noqa: F401
                self._api_key = resolved_key
                self._use_mock = False
            except ImportError:
                logger.warning("openai library not installed; using MockLLMClient")
                self._use_mock = True
        else:
            logger.info(
                "OPENAI_API_KEY not set or is PLACEHOLDER; using MockLLMClient"
            )
            self._use_mock = True

        if self._use_mock:
            from src.models.mock_client import MockLLMClient
            self._mock = MockLLMClient(model_name=model)
        else:
            import openai
            self._real_client = openai.AsyncOpenAI(api_key=self._api_key)

    @property
    def name(self) -> str:
        return self._model

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        if self._use_mock:
            return await self._mock.generate(prompt, system, max_tokens, temperature)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await self._real_client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
