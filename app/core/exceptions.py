class AppError(Exception):
    """Base application exception for centralized error mapping."""

    def __init__(self, message: str, status_code: int = 500, code: str = "INTERNAL_ERROR"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class AuthorizationError(AppError):
    def __init__(self, message: str = "Not authorized"):
        super().__init__(message=message, status_code=403, code="FORBIDDEN")


class ExternalServiceError(AppError):
    def __init__(self, message: str = "External service failure"):
        super().__init__(message=message, status_code=502, code="BAD_GATEWAY")
