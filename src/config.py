from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: str = Field(default="PLACEHOLDER", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="PLACEHOLDER", alias="ANTHROPIC_API_KEY")
    default_model: str = Field(default="mock", alias="DEFAULT_MODEL")
    judge_model: str = Field(default="mock", alias="JUDGE_MODEL")
    max_concurrent: int = Field(default=5, alias="MAX_CONCURRENT")
    db_path: str = Field(default="data/eval_results.db", alias="DB_PATH")
    prometheus_port: int = Field(default=8001, alias="PROMETHEUS_PORT")

    def is_openai_available(self) -> bool:
        return bool(
            self.openai_api_key
            and self.openai_api_key not in ("PLACEHOLDER", "")
        )

    def is_anthropic_available(self) -> bool:
        return bool(
            self.anthropic_api_key
            and self.anthropic_api_key not in ("PLACEHOLDER", "")
        )


settings = Settings()
