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


class ModelServerUnavailableError(CopilotError):
    """The model_server (classifier / NER / summarizer) is unreachable.

    Raised by `app.infra.model_client` when the HTTP call fails at the
    transport layer (timeout, DNS, connection refused). The agent loop
    catches this, returns a graceful string to the LLM, and the LLM
    apologizes to the user instead of the API 500'ing.
    """

    status_code = 503
    code = "model_server_unavailable"
    public_message = "Model server is temporarily unavailable."


class ToolExecutionError(CopilotError):
    """A tool reached the model_server but the tool itself failed.

    Distinct from `ModelServerUnavailableError` so the agent can choose
    different fallback copy: "tool errored" vs "service down".
    """

    status_code = 502
    code = "tool_execution_error"
    public_message = "A tool failed to execute."
