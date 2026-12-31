"""Control and status endpoints for the dynamic pgvector RAG sync scheduler."""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.scheduler import rag_scheduler

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


class RagScheduleRequest(BaseModel):
    interval_minutes: int = Field(..., ge=1, le=1440, description="Sync interval in minutes (1–1440).")


@router.get("/status")
async def get_rag_status() -> dict[str, Any]:
    """Inspect RAG sync configuration, dynamic cron interval, and last sync stats."""
    return rag_scheduler.status()


@router.post("/sync")
async def trigger_rag_sync() -> dict[str, Any]:
    """Run an immediate one-shot sync from RSamachar API into pgvector."""
    return await rag_scheduler.run_once(trigger="manual")


@router.put("/schedule")
async def update_rag_schedule(payload: RagScheduleRequest) -> dict[str, Any]:
    """Update the RAG sync cron interval dynamically without restarting the server."""
    try:
        return rag_scheduler.update_interval(payload.interval_minutes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
