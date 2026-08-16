from __future__ import annotations

import logging
from src.models.base import LLMClient

logger = logging.getLogger(__name__)


class AnthropicClient(LLMClient):
    """LLM client wrapping anthropic.AsyncAnthropic.

    Falls back to MockLLMClient when the API key is PLACEHOLDER or missing.
    """

    def __init__(
        self, model: str = "claude-3-haiku-20240307", api_key: str | None = None
    ) -> None:
        from src.config import settings

        resolved_key = api_key or settings.anthropic_api_key
        self._model = model

        if resolved_key and resolved_key not in ("PLACEHOLDER", ""):
            try:
                import anthropic  # noqa: F401
                self._api_key = resolved_key
                self._use_mock = False
            except ImportError:
                logger.warning("anthropic library not installed; using MockLLMClient")
                self._use_mock = True
        else:
            logger.info(
                "ANTHROPIC_API_KEY not set or is PLACEHOLDER; using MockLLMClient"
            )
            self._use_mock = True

        if self._use_mock:
            from src.models.mock_client import MockLLMClient
            self._mock = MockLLMClient(model_name=model)
        else:
            import anthropic
            self._real_client = anthropic.AsyncAnthropic(api_key=self._api_key)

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

        kwargs: dict = dict(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        if system:
            kwargs["system"] = system

        response = await self._real_client.messages.create(**kwargs)
        content_block = response.content[0]
        if hasattr(content_block, "text"):
            return content_block.text
        return str(content_block)
