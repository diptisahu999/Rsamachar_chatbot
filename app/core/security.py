from dataclasses import dataclass
from fastapi import Header
from app.core.exceptions import AuthorizationError


@dataclass(frozen=True)
class RequestContext:
    user_id: str
    tenant_id: str
    roles: tuple[str, ...] = ("user",)


async def get_request_context(
    x_user_id: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> RequestContext:
    """Placeholder auth context for Phase 1; replace with JWT/OIDC verification."""
    if not x_user_id or not x_tenant_id:
        raise AuthorizationError("Missing user or tenant context headers")
    return RequestContext(user_id=x_user_id, tenant_id=x_tenant_id)
