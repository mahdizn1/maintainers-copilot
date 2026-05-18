"""Audit log schemas."""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AuditLogCreate(BaseModel):
    actor: str
    action: str
    target: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AuditLogRead(AuditLogCreate):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
