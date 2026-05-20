"""add rag corpus tables

Revision ID: 09ed14877fc6
Revises: c1a5e0000002
Create Date: 2026-05-20 23:00:53.119730

Hand-edits applied after `alembic revision --autogenerate`:
  * Added `from pgvector.sqlalchemy import Vector` — autogenerate
    references `pgvector.sqlalchemy.vector.VECTOR` but never imports
    the module, so the file wouldn't even load otherwise.
  * Removed a spurious `op.drop_constraint('users_email_key', ...)`
    and the matching create in `downgrade`. The autogenerator gets
    confused because the initial migration created BOTH a
    UniqueConstraint and a unique index on `users.email`; Postgres
    collapses them and the diff incorrectly proposes dropping the
    constraint. Keeping email uniqueness intact.

The `TSVECTOR` + `Computed("to_tsvector('english', content)",
persisted=True)` column and its GIN index DID survive autogenerate
intact — left as-is.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "09ed14877fc6"
down_revision: Union[str, None] = "c1a5e0000002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "docs_corpus",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("source_url", sa.String(), nullable=False),
        sa.Column("chunk_id", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_docs_corpus_source_url"),
        "docs_corpus",
        ["source_url"],
        unique=False,
    )

    op.create_table(
        "issue_corpus",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("issue_url", sa.String(), nullable=False),
        sa.Column(
            "label",
            sa.Enum(
                "bug", "feature", "docs", "question", name="issue_label_enum"
            ),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column(
            "text_search",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("issue_url"),
    )
    op.create_index(
        "ix_issue_corpus_text_search",
        "issue_corpus",
        ["text_search"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_issue_corpus_text_search",
        table_name="issue_corpus",
        postgresql_using="gin",
    )
    op.drop_table("issue_corpus")
    op.drop_index(op.f("ix_docs_corpus_source_url"), table_name="docs_corpus")
    op.drop_table("docs_corpus")
    # The Postgres ENUM type lingers after the table drop — clean it up.
    sa.Enum(name="issue_label_enum").drop(op.get_bind(), checkfirst=True)
