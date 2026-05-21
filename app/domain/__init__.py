"""Pure Pydantic domain models.

These are the canonical in-memory shapes used by services. They are
deliberately decoupled from ORM models so that storage can evolve without
breaking the rest of the system.

Re-exports are flat so callers can write
`from app.domain import UserRead` instead of digging into submodules.
"""
from app.domain.audit import AuditLogCreate, AuditLogRead
from app.domain.auth import LoginRequest, RegisterRequest, Token
from app.domain.chat import ChatRequest, ChatResponse, Message
from app.domain.corpus import DocsCorpusRead, IssueCorpusRead
from app.domain.enums import IssueLabel, MemoryType, UserRole
from app.domain.inference import (
    ClassificationRequest,
    ClassificationResponse,
    ExtractedEntity,
    NERRequest,
    NERResponse,
    SummarizationRequest,
    SummarizationResponse,
)
from app.domain.memory import MemoryRead
from app.domain.users import UserCreate, UserInDB, UserRead
from app.domain.widget import (
    WidgetConfigBase,
    WidgetConfigCreate,
    WidgetConfigRead,
    WidgetTheme,
)

__all__ = [
    "AuditLogCreate",
    "AuditLogRead",
    "ChatRequest",
    "ChatResponse",
    "ClassificationRequest",
    "ClassificationResponse",
    "DocsCorpusRead",
    "ExtractedEntity",
    "IssueCorpusRead",
    "IssueLabel",
    "LoginRequest",
    "MemoryRead",
    "MemoryType",
    "Message",
    "NERRequest",
    "NERResponse",
    "RegisterRequest",
    "SummarizationRequest",
    "SummarizationResponse",
    "Token",
    "UserCreate",
    "UserInDB",
    "UserRead",
    "UserRole",
    "WidgetConfigBase",
    "WidgetConfigCreate",
    "WidgetConfigRead",
    "WidgetTheme",
]
