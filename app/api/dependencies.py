from collections.abc import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import Settings, get_settings
from app.core.security import RequestContext, get_request_context
from app.database.connection import get_db_session
from fastapi import Depends


def get_app_settings() -> Settings:
    return get_settings()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async for session in get_db_session():
        yield session


async def get_auth_context(ctx: RequestContext = Depends(get_request_context)) -> RequestContext:
    return ctx
