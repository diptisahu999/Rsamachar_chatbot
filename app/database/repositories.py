"""Tenant-scoped SQLAlchemy 2.0 repository layer."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Conversation, Document, ExecutionLog, Message


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_conversation(
        self, tenant_id: str, user_id: int, title: str | None = None
    ) -> Conversation:
        conv = Conversation(tenant_id=tenant_id, user_id=user_id, title=title)
        self._session.add(conv)
        await self._session.flush()
        return conv

    async def add_message(
        self,
        tenant_id: str,
        conversation_id: int,
        role: str,
        content: str,
        citations: dict | None = None,
    ) -> Message:
        msg = Message(
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations,
        )
        self._session.add(msg)
        await self._session.flush()
        return msg


class ExecutionLogRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def record(
        self,
        *,
        tenant_id: str,
        request_id: str,
        route_category: str,
        sources_used: dict,
        latency_ms: int,
        status: str,
        error_detail: str | None = None,
    ) -> None:
        log = ExecutionLog(
            tenant_id=tenant_id,
            request_id=request_id,
            route_category=route_category,
            sources_used=sources_used,
            latency_ms=latency_ms,
            status=status,
            error_detail=error_detail,
        )
        self._session.add(log)
        await self._session.flush()


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_for_tenant(self, tenant_id: str, user_id: str) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.tenant_id == tenant_id)
            .where(
                (Document.access_level.in_(["tenant", "public"]))
                | (
                    (Document.access_level == "private")
                    & (Document.owner_user_id == user_id)
                )
            )
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
