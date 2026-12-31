# app/api/routes/__init__.py
"""Route modules for the askRSamachar FastAPI service."""

from app.api.routes import chat, documents, health, tools

__all__ = ["chat", "documents", "health", "tools"]
