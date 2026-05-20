"""Add Memory.label for RAG intent filtering

Revision ID: c1a5e0000002
Revises: c1a5e0000001
Create Date: 2026-05-21

The classifier (model_server /classify) tags each memory with one of
bug | docs | feature | question. `app.repositories.memory_repo.
search_by_embedding` uses this to narrow the RAG search so a "bug"
question doesn't surface docs-tagged memories. Nullable to accommodate
rows that predate the classifier.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c1a5e0000002"
down_revision: Union[str, None] = "c1a5e0000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column("label", sa.String(length=32), nullable=True),
    )
    op.create_index(op.f("ix_memories_label"), "memories", ["label"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_memories_label"), table_name="memories")
    op.drop_column("memories", "label")
