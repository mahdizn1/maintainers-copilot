"""Database session and Alembic environment.

Repositories pull an async session from here. Services own the transaction
boundary; repositories never commit.
"""
