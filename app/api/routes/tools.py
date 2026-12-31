"""Read-only endpoint exposing registered external API tool metadata (no secrets)."""

from typing import Any

from fastapi import APIRouter

from app.services.api_client import build_default_api_registry

router = APIRouter(prefix="/api/v1", tags=["tools"])


@router.get("/tools")
async def list_tools() -> dict[str, list[dict[str, Any]]]:
    """List allowlisted external API tools without exposing tokens or credentials."""
    registry = build_default_api_registry()
    return {"tools": registry.list_metadata()}
