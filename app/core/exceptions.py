"""Domain exception hierarchy.

Services and repositories raise these. The FastAPI exception handler in
`app.main` maps them to HTTP responses. Routers MUST NOT leak raw tracebacks
or third-party exceptions to clients.
"""
from __future__ import annotations


class CopilotError(Exception):
    """Base class for all domain errors."""

    status_code: int = 500
    code: str = "internal_error"
    public_message: str = "An unexpected error occurred."

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.public_message)


class NotFoundError(CopilotError):
    status_code = 404
    code = "not_found"
    public_message = "Resource not found."


class AuthenticationError(CopilotError):
    status_code = 401
    code = "unauthenticated"
    public_message = "Authentication required."


class AuthorizationError(CopilotError):
    status_code = 403
    code = "forbidden"
    public_message = "Not allowed."


class ValidationError(CopilotError):
    status_code = 422
    code = "validation_error"
    public_message = "Request payload is invalid."


class RateLimitedError(CopilotError):
    status_code = 429
    code = "rate_limited"
    public_message = "Too many requests."


class UpstreamError(CopilotError):
    """A required external dependency (LLM, Vault, MinIO, …) failed."""

    status_code = 502
    code = "upstream_error"
    public_message = "An upstream dependency is unavailable."
