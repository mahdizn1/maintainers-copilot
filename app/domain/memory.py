"""Memory domain schemas.

The embedding vector is deliberately omitted from the read model — it is
storage-shaped (768 floats), not something callers ever inspect through
this layer. If RAG retrieval ever needs to surface the vector, model it
as a separate `MemoryWithEmbedding` shape rather than fattening this one.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.domain.enums import MemoryType


class MemoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    memory_type: MemoryType
    content: str
    # Nullable in the schema because the model_validate() path can be
    # exercised in tests against fixtures that pre-date the column. ORM
    # rows from production always carry a non-NULL value (server_default).
    created_at: datetime | None = None
