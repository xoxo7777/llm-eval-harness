from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from src.models.registry import ModelRegistry

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    available_models: list[str]
    version: str = "1.0.0"


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint. Returns status and registered models."""
    return HealthResponse(
        status="ok",
        available_models=ModelRegistry.list_available(),
    )


@router.get("/")
async def root() -> dict:
    """Root endpoint with API summary."""
    return {
        "name": "llm-eval-harness",
        "version": "1.0.0",
        "description": "LLM evaluation framework — benchmarks, safety, and red-teaming",
        "docs": "/docs",
        "health": "/health",
    }
