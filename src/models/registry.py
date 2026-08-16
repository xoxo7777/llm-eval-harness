from __future__ import annotations

import logging
from typing import ClassVar

from src.models.base import LLMClient
from src.models.mock_client import MockLLMClient

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Maps model names to LLMClient instances.

    Automatically detects available API keys and registers real clients
    or mock fallbacks accordingly.
    """

    _clients: ClassVar[dict[str, LLMClient]] = {}

    @classmethod
    def register(cls, client: LLMClient) -> None:
        cls._clients[client.name] = client
        logger.debug("Registered model: %s", client.name)

    @classmethod
    def get_client(cls, name: str) -> LLMClient:
        if name not in cls._clients:
            raise KeyError(
                f"Model '{name}' not found. Available: {list(cls._clients.keys())}"
            )
        return cls._clients[name]

    @classmethod
    def list_available(cls) -> list[str]:
        return list(cls._clients.keys())

    @classmethod
    def initialize_defaults(cls) -> None:
        """Register default clients based on available API keys."""
        from src.config import settings
        from src.models.openai_client import OpenAIClient
        from src.models.anthropic_client import AnthropicClient

        # Always register mock
        mock = MockLLMClient(model_name="mock")
        cls.register(mock)

        # Register OpenAI clients (with fallback)
        for openai_model in ["gpt-4o-mini", "gpt-4o"]:
            cls.register(OpenAIClient(model=openai_model))

        # Register Anthropic clients (with fallback)
        for anthropic_model in [
            "claude-3-haiku-20240307",
            "claude-3-5-sonnet-20241022",
        ]:
            cls.register(AnthropicClient(model=anthropic_model))

        # Alias for configured defaults
        default = settings.default_model
        if default not in cls._clients:
            logger.warning(
                "DEFAULT_MODEL '%s' not found; aliasing to 'mock'", default
            )
            cls._clients[default] = cls._clients["mock"]

        judge = settings.judge_model
        if judge not in cls._clients:
            logger.warning(
                "JUDGE_MODEL '%s' not found; aliasing to 'mock'", judge
            )
            cls._clients[judge] = cls._clients["mock"]

        logger.info("ModelRegistry initialized: %s", cls.list_available())
