"""Shared test fixtures."""
from __future__ import annotations

from uuid import UUID

import pytest


@pytest.fixture
def user_id_a() -> UUID:
    return UUID("11111111-1111-1111-1111-111111111111")


@pytest.fixture
def user_id_b() -> UUID:
    return UUID("22222222-2222-2222-2222-222222222222")
