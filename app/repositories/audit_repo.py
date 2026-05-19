"""SQL for the `audit_logs` table.

Append-only by contract: there is no update() and no delete() — the audit
trail is immutable from this code path. If a row is ever wrong, fix it
out of band and record *that* as another audit row.
"""
from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditLog
from app.domain.audit import AuditLogRead


async def create(
    session: AsyncSession,
    *,
    actor: str,
    action: str,
    target: str,
) -> AuditLogRead:
    """INSERT a single audit row.

    Does NOT commit. The caller's `async with session.begin()` block owns
    the transaction so the audit insert can be batched atomically with
    whatever business write triggered it.
    """
    row = AuditLog(actor=actor, action=action, target=target)
    session.add(row)
    await session.flush()
    return AuditLogRead.model_validate(row)
