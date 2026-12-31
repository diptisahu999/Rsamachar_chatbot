"""Reusable async HTTPX client for allowlisted external application APIs.

Handles auth header injection, timeouts, bounded retries, URL allowlisting,
and normalized error reporting without leaking secrets to the LLM.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, ExternalServiceError

HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
RSAMACHAR_SEARCH_API_NAME = "rsamachar_search"


@dataclass(frozen=True)
class ExternalApiSpec:
    """Configuration contract for a single external REST endpoint."""

    name: str
    base_url: str
    path: str
    method: HttpMethod = "GET"
    timeout_seconds: float = 3.0
    max_retries: int = 1
    auth_header_name: str = "Authorization"
    auth_token: str | None = None
    requires_confirmation: bool = False
    allowed_tenants: tuple[str, ...] = ()  # Empty tuple = all authenticated tenants


class ExternalApiRegistry:
    """In-memory registry of developer-supplied API endpoints."""

    def __init__(self) -> None:
        self._specs: dict[str, ExternalApiSpec] = {}

    def register(self, spec: ExternalApiSpec) -> None:
        """Register or replace an allowlisted API specification by name."""
        if not spec.path.startswith("/"):
            raise ValueError(f"API path for '{spec.name}' must start with '/'")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ExternalApiSpec:
        """Fetch a registered API spec or raise an application error."""
        if name not in self._specs:
            raise AppError(f"Unknown API tool '{name}'", status_code=404, code="API_NOT_REGISTERED")
        return self._specs[name]

    def list_metadata(self) -> list[dict[str, Any]]:
        """Return safe metadata (no tokens or secrets) for /api/v1/tools."""
        return [
            {
                "name": spec.name,
                "method": spec.method,
                "path": spec.path,
                "requires_confirmation": spec.requires_confirmation,
                "timeout_seconds": spec.timeout_seconds,
            }
            for spec in self._specs.values()
        ]


class ExternalApiClient:
    """Executes allowlisted API calls with tenant checks, TTL GET caching, circuit breaker, retries, and timeouts."""

    def __init__(
        self,
        registry: ExternalApiRegistry,
        *,
        cache_ttl_seconds: float = 60.0,
        circuit_cooldown_seconds: float = 60.0,
    ) -> None:
        self._registry = registry
        self._cache_ttl_seconds = cache_ttl_seconds
        self._circuit_cooldown_seconds = circuit_cooldown_seconds
        self._cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._circuit_open_until: dict[tuple[str, str], float] = {}

    async def call(
        self,
        api_name: str,
        *,
        tenant_id: str,
        path_params: dict[str, str] | None = None,
        query_params: dict[str, Any] | None = None,
        json_payload: dict[str, Any] | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Execute a registered external API call safely."""
        spec = self._registry.get(api_name)

        # Enforce tenant allowlist when configured on the endpoint
        if spec.allowed_tenants and tenant_id not in spec.allowed_tenants:
            raise ExternalServiceError(f"Tenant '{tenant_id}' is not allowed for '{api_name}'")

        # Gate sensitive write operations behind explicit confirmation
        if spec.requires_confirmation and not confirmed:
            raise AppError(
                f"Action '{api_name}' requires explicit confirmation before execution",
                status_code=409,
                code="CONFIRMATION_REQUIRED",
            )

        # Fast-fail when circuit is open so RAG/fallback responds immediately during API outages
        cb_key = (tenant_id, api_name)
        open_until = self._circuit_open_until.get(cb_key, 0.0)
        if self._circuit_cooldown_seconds > 0 and time.monotonic() < open_until:
            raise ExternalServiceError(
                f"External API '{api_name}' temporarily bypassed (circuit open after recent failure)"
            )

        # Serve cached GET responses within TTL for instant repeated/sidebar queries
        cache_key: tuple[Any, ...] | None = None
        if spec.method == "GET" and self._cache_ttl_seconds > 0:
            cache_key = (
                api_name,
                tenant_id,
                tuple(sorted((path_params or {}).items())),
                tuple(sorted((str(k), str(v)) for k, v in (query_params or {}).items())),
            )
            cached = self._cache.get(cache_key)
            if cached and (time.monotonic() - cached[0]) < self._cache_ttl_seconds:
                return cached[1]

        # Prevent path traversal or arbitrary URL overrides
        safe_path = spec.path
        if path_params:
            for key, val in path_params.items():
                clean_val = str(val).strip().strip("/")
                if "/" in clean_val or ".." in clean_val:
                    raise ValueError(f"Invalid path parameter '{key}'")
                safe_path = safe_path.replace(f"{{{key}}}", clean_val)

        url = f"{spec.base_url.rstrip('/')}{safe_path}"
        headers: dict[str, str] = {"X-Tenant-Id": tenant_id, "Accept": "application/json"}
        if spec.auth_token:
            headers[spec.auth_header_name] = spec.auth_token

        last_error: Exception | None = None
        for attempt in range(spec.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=spec.timeout_seconds) as client:
                    response = await client.request(
                        method=spec.method,
                        url=url,
                        headers=headers,
                        params=query_params,
                        json=json_payload,
                    )
                    response.raise_for_status()
                    data = response.json() if response.content else {}
                    payload = {"api": api_name, "status_code": response.status_code, "data": data}
                    self._circuit_open_until.pop(cb_key, None)
                    if cache_key is not None:
                        self._cache[cache_key] = (time.monotonic(), payload)
                    return payload
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < spec.max_retries:
                    await asyncio.sleep(0.2 * (2**attempt))  # Exponential backoff
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                # Open circuit on auth failures (401/403) so broken tokens fail fast too
                if status_code in {401, 403} and self._circuit_cooldown_seconds > 0:
                    self._circuit_open_until[cb_key] = time.monotonic() + self._circuit_cooldown_seconds
                # Do not retry 4xx client errors; retry 5xx transient server failures
                if status_code < 500 or attempt >= spec.max_retries:
                    if status_code >= 500 and self._circuit_cooldown_seconds > 0:
                        self._circuit_open_until[cb_key] = time.monotonic() + self._circuit_cooldown_seconds
                    raise ExternalServiceError(
                        f"External API '{api_name}' returned HTTP {status_code}"
                    ) from exc
                last_error = exc
                await asyncio.sleep(0.2 * (2**attempt))

        if self._circuit_cooldown_seconds > 0:
            self._circuit_open_until[cb_key] = time.monotonic() + self._circuit_cooldown_seconds
        raise ExternalServiceError(f"External API '{api_name}' failed after retries: {last_error}")


def build_default_api_registry(settings: Settings | None = None) -> ExternalApiRegistry:
    """Create a registry pre-populated with configured external RSamachar endpoints."""
    cfg = settings or get_settings()
    registry = ExternalApiRegistry()
    registry.register(
        ExternalApiSpec(
            name=RSAMACHAR_SEARCH_API_NAME,
            base_url=cfg.rsamachar_api_base_url,
            path=cfg.rsamachar_api_path,
            method="GET",
            timeout_seconds=3.0,
            max_retries=1,
            auth_header_name="rtoken",
            auth_token=cfg.rsamachar_api_token or None,
        )
    )
    return registry


def build_default_api_client(settings: Settings | None = None) -> ExternalApiClient:
    """Construct an `ExternalApiClient` backed by the default configured registry."""
    return ExternalApiClient(build_default_api_registry(settings))
