"""Add Memory.created_at for the inspector endpoint

Revision ID: c1a5e0000003
Revises: c1a5e0000002
Create Date: 2026-05-21

The GET /api/memory inspector surfaces *when* the Copilot saved each
fact. Existing rows are backfilled with `now()` at migration time so
the column can land NOT NULL — the exact timestamp doesn't matter for
pre-feature rows, but a uniform shape downstream does.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c1a5e0000003"
down_revision: Union[str, None] = "c1a5e0000002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )


def downgrade() -> None:
    op.drop_column("memories", "created_at")
